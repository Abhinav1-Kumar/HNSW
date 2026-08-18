#include <iostream>
#include <vector>
#include <queue>
#include <cmath>
#include <random>
#include <chrono>
#include <algorithm>
#include <set>
#include <map> 
#include <faiss/IndexHNSW.h>
#include <fstream>
#include <sstream>  

using namespace std;

struct Hnsw{
    int M;
    int ef_candidates;
    int ef_search;
    int max_level;
    int ep;
    int dim;
    
    vector<float> flat_embeddings;
    vector<pair<int, float>> flat_neighbors;
    vector<size_t> offsets;     
    vector<int> neighbor_counts; 
    vector<int> levels;         
};

struct Node{
    int id;
    int level;
};

int calculate_level(int M){
    static thread_local mt19937 gen(random_device{}());
    static thread_local uniform_real_distribution<float> dist(0.0f, 1.0f);
    float u = dist(gen);
    return floor(-log(u)/log(M));
}

void normalize(vector<float>& v) {
    float norm = 0.0f;
    for (float x : v) norm += x * x;
    norm = sqrt(norm);
    if (norm > 0) {
        for (float& x : v) x /= norm;
    }
}

vector<vector<float>> generate_random_dataset(int n, int dim) {
    static mt19937 gen(42);  
    static normal_distribution<float> dist(0.0f, 1.0f);
    vector<vector<float>> data(n, vector<float>(dim));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < dim; j++) {
            data[i][j] = dist(gen);
        }
        normalize(data[i]);
    }
    return data;
}

inline float cal_distance(const vector<float>& data, int idx1, int idx2, int dim){
    float a = 0.0;
    int start1 = idx1 * dim;
    int start2 = idx2 * dim;
    for(int i=0;i<dim;i++) a+=data[start1+i]*data[start2+i];
    return 1.0-a;
}

vector<pair<int, float>> heuristic_select(Hnsw& hnsw, const vector<pair<int, float>>& current_neighbors, int new_id, float new_dist) {
    vector<pair<float, int>> pool;
    pool.reserve(current_neighbors.size() + 1);
    for(auto& p : current_neighbors) pool.push_back({p.second, p.first});
    pool.push_back({new_dist, new_id});
    
    sort(pool.begin(), pool.end()); 
    vector<pair<int, float>> selected;
    selected.reserve(hnsw.M);
    for(auto& p : pool) {
        if(selected.size() >= hnsw.M) break;
        bool is_diverse = true;
        for(auto& s : selected) {
            float dist_between = cal_distance(hnsw.flat_embeddings, p.second, s.first, hnsw.dim);
            if(dist_between < p.first) {
                is_diverse = false; 
                break;
            }
        }
        if(is_diverse) {
            selected.push_back({p.second, p.first});
        }
    }
    return selected;
}

inline vector<float> cal_distance_batch(const vector<float>& data, int idx1, const vector<pair<int, float>>& neighbors, int dim){
    vector<float> a(neighbors.size());
    int start1 = idx1 * dim;
    int idx = 0;
    for(auto& [v, dis] : neighbors) {
        int start2 = v*dim;
        for(int i=0;i<dim;i++) a[idx]+=data[start1+i]*data[start2+i];
        a[idx] = 1.0-a[idx];
        idx++;
    }
    return a;
}

inline size_t get_neighbor_start(const Hnsw& hnsw, int u, int l) {
    return hnsw.offsets[u] + (size_t)l * hnsw.M;
}

inline int& get_neighbor_count(Hnsw& hnsw, int u, int l) {
    return hnsw.neighbor_counts[(hnsw.offsets[u] / hnsw.M) + l];
}

void build_hnsw(Hnsw &hnsw){
    int n = hnsw.levels.size();
    vector<int> visited(n,-1);
    int visit_count = 0;
    vector<pair<int, float>> temp_neighbors_storage;
    temp_neighbors_storage.reserve(hnsw.M);

    for(int i=0;i<n;i++){
        int level = hnsw.levels[i];
        int max_level = hnsw.max_level;
        if(max_level == -1){
            hnsw.max_level = level;
            hnsw.ep = i;
            continue;
        }
        int curr = hnsw.ep;
        for(int j=max_level;j>level;j--){
            float dis = cal_distance(hnsw.flat_embeddings, curr, i, hnsw.dim);
            bool changed = true;
            while(changed){
                changed = false;
                int count = get_neighbor_count(hnsw, curr, j);
                size_t start = get_neighbor_start(hnsw, curr, j);
                for(int k=0; k<count; k++){
                    int v = hnsw.flat_neighbors[start+k].first;
                    float d_v = cal_distance(hnsw.flat_embeddings, v, i, hnsw.dim);
                    if(d_v < dis){
                        dis = d_v;
                        curr = v;
                        changed = true;
                    }
                }
            }
        }

        for(int j=min(level, max_level);j>=0;j--){
            visit_count++;
            priority_queue<pair<float,int>> results;
            priority_queue<pair<float,int>, vector<pair<float,int>>, greater<pair<float,int>>> candidates;
            float dis = cal_distance(hnsw.flat_embeddings, curr, i, hnsw.dim);
            results.push({dis, curr});
            candidates.push({dis,curr});
            float min_layer_dist = dis;
            int best_node_in_layer = curr;

            while(!candidates.empty()){
                auto [d, v] = candidates.top();
                candidates.pop();
                if(visited[v]==visit_count) continue;
                visited[v] = visit_count;
                if(d > results.top().first && results.size() == hnsw.ef_candidates) break;
                
                int count = get_neighbor_count(hnsw, v, j);
                size_t start = get_neighbor_start(hnsw, v, j);
                
                temp_neighbors_storage.clear();
                for(int k=0; k<count; k++) {
                    temp_neighbors_storage.push_back(hnsw.flat_neighbors[start+k]);
                }

                vector<float> d_u_batch = cal_distance_batch(hnsw.flat_embeddings, i, temp_neighbors_storage, hnsw.dim);
                int idx = 0;
                for(auto [u, temp_dis] : temp_neighbors_storage){
                    float d_u = d_u_batch[idx];
                    idx++;
                    if(results.size() < hnsw.ef_candidates || d_u < results.top().first){
                        results.push({d_u, u});
                        candidates.push({d_u, u});
                        if(results.size() > hnsw.ef_candidates) results.pop();
                        if(d_u < min_layer_dist){
                            min_layer_dist = d_u;
                            best_node_in_layer = u;
                        }
                    }
                }
            }

            vector<pair<int, float>> forward_candidates;
            while(!results.empty()){
                forward_candidates.push_back({results.top().second, results.top().first});
                results.pop();
            }

            sort(forward_candidates.begin(), forward_candidates.end(), [](const pair<int,float>& a, const pair<int,float>& b){
                return a.second < b.second;
            });

            vector<pair<int, float>> selected_neighbors;
            selected_neighbors.reserve(hnsw.M);
            for(auto& cand : forward_candidates){
                if(selected_neighbors.size() >= hnsw.M) break;
                bool is_diverse = true;
                for(auto& existing : selected_neighbors){
                    float dist_between = cal_distance(hnsw.flat_embeddings, cand.first, existing.first, hnsw.dim);
                    if(dist_between < cand.second){
                        is_diverse = false;
                        break;
                    }
                }
                if(is_diverse){
                    selected_neighbors.push_back(cand);
                }
            }
            
            size_t my_start = get_neighbor_start(hnsw, i, j);
            get_neighbor_count(hnsw, i, j) = selected_neighbors.size();
            for(size_t k=0; k<selected_neighbors.size(); k++){
                hnsw.flat_neighbors[my_start+k] = selected_neighbors[k];
            }

            for(auto& neighbor : selected_neighbors){
                int v = neighbor.first;
                float d = neighbor.second;
                
                temp_neighbors_storage.clear();
                int v_count = get_neighbor_count(hnsw, v, j);
                size_t v_start = get_neighbor_start(hnsw, v, j);
                
                for(int k=0; k<v_count; k++) temp_neighbors_storage.push_back(hnsw.flat_neighbors[v_start+k]);
                
                vector<pair<int, float>>& v_neighbors = temp_neighbors_storage;
                if(v_neighbors.size() < hnsw.M){
                    v_neighbors.push_back({i, d});
                } else {
                    v_neighbors = heuristic_select(hnsw, v_neighbors, i, d);
                }
                
                get_neighbor_count(hnsw, v, j) = v_neighbors.size();
                for(size_t k=0; k<v_neighbors.size(); k++) hnsw.flat_neighbors[v_start+k] = v_neighbors[k];
            }
            curr = best_node_in_layer;
        }
        if(max_level < level){
            hnsw.max_level = level;
            hnsw.ep = i;
        }
    }
}


inline float cal_distance_query(const vector<float>& data, int idx1, const vector<float>& query, int dim){
    float a = 0.0;
    int start1 = idx1 * dim; 
    for(int i = 0; i < dim; i++){
        a += data[start1 + i] * query[i];
    }
    return 1.0 - a;
}

priority_queue<pair<float,int>> search_hnsw(Hnsw &hnsw, vector<float> &query, int k, vector<int> &visited, int &visit_count){
    priority_queue<pair<float,int>> answer;
    int curr = hnsw.ep;
    for(int l=hnsw.max_level;l>=1;l--){
        float dis = cal_distance_query(hnsw.flat_embeddings, curr, query, hnsw.dim);
        bool changed = true;
        while(changed){
            changed = false;
            int count = get_neighbor_count(hnsw, curr, l);
            size_t start = get_neighbor_start(hnsw, curr, l);
            for(int k=0; k<count; k++){
                int v = hnsw.flat_neighbors[start+k].first;
                float d_v = cal_distance_query(hnsw.flat_embeddings, v, query, hnsw.dim);
                if(d_v <dis){
                    dis = d_v;
                    curr = v;
                    changed = true;
                }
            }
        }
    }
    priority_queue<pair<float,int>, vector<pair<float,int>>, greater<pair<float,int>>> candidates;
    priority_queue<pair<float,int>> results;
    float dis = cal_distance_query(hnsw.flat_embeddings, curr, query, hnsw.dim);
    results.push({dis, curr});
    candidates.push({dis,curr});
    visit_count++;
    while(!candidates.empty()){
        auto [d, v] = candidates.top();
        candidates.pop();
        if(visited[v]==visit_count) continue;
        visited[v] = visit_count;
        if(d > results.top().first && results.size() == hnsw.ef_search) break;
        
        int count = get_neighbor_count(hnsw, v, 0);
        size_t start = get_neighbor_start(hnsw, v, 0);
        
        for(int k=0; k<count; k++){
            int u = hnsw.flat_neighbors[start+k].first;
            float d_u = cal_distance_query(hnsw.flat_embeddings, u, query, hnsw.dim);
            if(results.size() < hnsw.ef_search || d_u < results.top().first){
                results.push({d_u, u});
                candidates.push({d_u, u});
                if(results.size() > hnsw.ef_search) results.pop();
            }
        }
    }
    while(!results.empty()){
        while(results.size() > k){
            results.pop();
        }
        auto [d, v] = results.top();
        results.pop();
        answer.push({d, v});
    }
    return answer;
}

bool load_glove(
    const string& path,
    int max_vectors,
    vector<vector<float>>& data
) {
    ifstream fin(path);
    if (!fin) {
        cerr << "Failed to open GloVe file\n";
        return false;
    }

    string line;
    while ((int)data.size() < max_vectors && getline(fin, line)) {
        stringstream ss(line);
        string word;
        ss >> word; 

        vector<float> vec;
        float x;
        while (ss >> x) vec.push_back(x);

        if (!vec.empty()) {
            normalize(vec);   
            data.push_back(move(vec));
        }
    }

    cout << "Loaded " << data.size() << " GloVe vectors\n";
    return true;
}

int main() {
    int n_queries = 1000; // number of queries
    int K = 10;

    vector<vector<float>> data;
    if (!load_glove("data/glove.6B.300d.txt", 1000000, data)) {
        return 1; // fail if cannot load
    }

    size_t n = data.size();   // actual number of loaded vectors
    if (n == 0) {
        cerr << "No GloVe vectors loaded!\n";
        return 1;
    }

    int dim = data[0].size(); // = 100

    vector<vector<float>> queries;
    mt19937 gen(42);
    uniform_int_distribution<size_t> dist(0, n - 1);
    for (int i = 0; i < n_queries; i++) {
        queries.push_back(data[dist(gen)]);
    }

    Hnsw hnsw = {32, 200, 200, -1, -1, dim};

    cout << "--- Custom HNSW ---" << endl;

    // Use actual number of vectors n
    hnsw.flat_embeddings.resize(n * dim);
    for (size_t i = 0; i < n; i++) {
        for (int j = 0; j < dim; j++) {
            hnsw.flat_embeddings[i * dim + j] = data[i][j];
        }
    }
    
    cout << "Initializing Graph Structure..." << endl;
    hnsw.levels.resize(n);
    hnsw.offsets.resize(n);
    size_t total_capacity = 0;
    
    for (size_t i = 0; i < n; i++) {
        int level = calculate_level(hnsw.M);
        hnsw.levels[i] = level;
        hnsw.offsets[i] = total_capacity;
        total_capacity += (size_t)(level + 1) * hnsw.M;
    }
    
    hnsw.flat_neighbors.resize(total_capacity);
    hnsw.neighbor_counts.resize(total_capacity / hnsw.M + n, 0); 

    cout << "Building Index..." << endl;
    auto start_build = chrono::high_resolution_clock::now();
    build_hnsw(hnsw);
    auto end_build = chrono::high_resolution_clock::now();
    chrono::duration<double> build_time = end_build - start_build;
    cout << "Custom Build Time: " << build_time.count() << "s" << endl;

    // Ground truth & search
    int correct_hits = 0;
    auto start_search = chrono::high_resolution_clock::now();

    vector<set<int>> ground_truths(n_queries);
    for (int i = 0; i < n_queries; i++) {
        priority_queue<pair<float, int>> gt_queue;
        for (size_t j = 0; j < n; j++) {
            float d = cal_distance_query(hnsw.flat_embeddings, j, queries[i], hnsw.dim);
            gt_queue.push({d, int(j)});
            if (gt_queue.size() > K) gt_queue.pop();
        }
        while (!gt_queue.empty()) {
            ground_truths[i].insert(gt_queue.top().second);
            gt_queue.pop();
        }
    }

    vector<int> visited(n, -1);
    int visit_count = 0;
    for (int i = 0; i < n_queries; i++) {
        auto result_queue = search_hnsw(hnsw, queries[i], K, visited, visit_count);
        while (!result_queue.empty()) {
            if (ground_truths[i].count(result_queue.top().second)) correct_hits++;
            result_queue.pop();
        }
    }
    auto end_search = chrono::high_resolution_clock::now();
    chrono::duration<double> search_time = end_search - start_search;
    cout << "Recall@" << K << ": " << (float)correct_hits / (n_queries * K) * 100 << "%" << endl;
    cout << "QPS: " << n_queries / search_time.count() << endl;
    
    vector<float> flat_data;
    for (auto &vec : data) flat_data.insert(flat_data.end(), vec.begin(), vec.end());

    vector<float> flat_queries;
    for (auto &vec : queries) flat_queries.insert(flat_queries.end(), vec.begin(), vec.end());

    faiss::IndexHNSWFlat faiss_index(dim, 32, faiss::METRIC_INNER_PRODUCT);
    faiss_index.hnsw.efConstruction = 200;

    auto start_faiss_build = chrono::high_resolution_clock::now();
    faiss_index.add(n, flat_data.data());
    auto end_faiss_build = chrono::high_resolution_clock::now();

    cout << "Faiss Build Time: " << chrono::duration<double>(end_faiss_build - start_faiss_build).count() << "s" << endl;

    vector<float> faiss_distances(n_queries * K);
    vector<faiss::idx_t> faiss_labels(n_queries * K);

    cout << "\n--- Faiss Tuning Experiment ---" << endl;
    vector<int> test_efs = {100, 200, 400};

    for (int ef : test_efs) {
        faiss_index.hnsw.efSearch = ef;

        auto start = chrono::high_resolution_clock::now();
        faiss_index.search(n_queries, flat_queries.data(), K, faiss_distances.data(), faiss_labels.data());
        auto end = chrono::high_resolution_clock::now();

        int hits = 0;
        for (int i = 0; i < n_queries; i++) {
            for (int j = 0; j < K; j++) {
                if (ground_truths[i].count(faiss_labels[i * K + j])) hits++;
            }
        }

        float recall = (float)hits / (n_queries * K) * 100;
        float qps = n_queries / chrono::duration<double>(end - start).count();
        cout << "ef_search=" << ef << " -> Recall: " << recall << "% | QPS: " << int(qps) << endl;
    }

    return 0;
}