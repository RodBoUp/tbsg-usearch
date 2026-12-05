//probar la busqueda y el guardado de tbsg
//compilar: g++ -O3 -march=native -std=c++17 -static -I..\usearch\include test_search.cpp -o test_search
//ejecutar: test_search
//ejecutar: test_search ..\datos\sift\base.bin ..\datos\sift\consultas.bin 20000
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include <usearch/index_tbsg.hpp>

using namespace std;
using namespace unum::usearch;

struct dataset_t {
    size_t n = 0;
    size_t d = 0;
    vector<float> values;
    const float* row(size_t i) const { return &values[i * d]; }
};

dataset_t read_dataset(const char* path, size_t limit) {
    dataset_t data;
    FILE* file = fopen(path, "rb");
    if (!file) {
        printf("cannot open %s\n", path);
        exit(1);
    }
    int header[2];
    if (fread(header, 4, 2, file) != 2) {
        printf("empty file %s\n", path);
        exit(1);
    }
    data.n = header[0];
    data.d = header[1];
    if (limit > 0 && limit < data.n)
        data.n = limit;
    data.values.resize(data.n * data.d);
    if (fread(data.values.data(), 4, data.values.size(), file) != data.values.size()) {
        printf("incomplete file %s\n", path);
        exit(1);
    }
    fclose(file);
    return data;
}

dataset_t make_groups(size_t n, size_t d, size_t groups, mt19937& rng) {
    normal_distribution<float> gauss(0, 1);
    vector<float> centers(groups * d);
    for (size_t i = 0; i < centers.size(); i++)
        centers[i] = 10 * gauss(rng);
    dataset_t data;
    data.n = n;
    data.d = d;
    data.values.resize(n * d);
    for (size_t i = 0; i < n; i++) {
        size_t g = rng() % groups;
        for (size_t j = 0; j < d; j++)
            data.values[i * d + j] = centers[g * d + j] + gauss(rng);
    }
    return data;
}

vector<size_t> exact_neighbors(dataset_t const& base, const float* query, size_t k) {
    vector<pair<float, size_t> > all(base.n);
    for (size_t i = 0; i < base.n; i++) {
        float sum = 0;
        for (size_t j = 0; j < base.d; j++) {
            float t = query[j] - base.row(i)[j];
            sum += t * t;
        }
        all[i] = make_pair(sum, i);
    }
    partial_sort(all.begin(), all.begin() + k, all.end());
    vector<size_t> result;
    for (size_t t = 0; t < k; t++)
        result.push_back(all[t].second);
    return result;
}

double run_queries(index_tbsg_t const& index, dataset_t const& queries, size_t k, vector<vector<default_key_t> >& found) {
    found.assign(queries.n, vector<default_key_t>(k));
    index.search(queries.row(0), k);
    chrono::steady_clock::time_point t0 = chrono::steady_clock::now();
    for (size_t q = 0; q < queries.n; q++) {
        index_tbsg_t::search_result_t result = index.search(queries.row(q), k);
        found[q].resize(result.dump_to(found[q].data()));
    }
    double seconds = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    return 1000 * seconds / queries.n;
}

double recall(vector<vector<default_key_t> > const& found, vector<vector<size_t> > const& exact) {
    size_t hits = 0;
    size_t total = 0;
    for (size_t q = 0; q < found.size(); q++) {
        for (size_t t = 0; t < found[q].size(); t++)
            hits += count(exact[q].begin(), exact[q].end(), (size_t)found[q][t]);
        total += exact[q].size();
    }
    return hits / (double)total;
}

int main(int argc, char** argv) {
    size_t k = 50;
    dataset_t base;
    dataset_t queries;
    if (argc >= 3) {
        size_t limit = 0;
        if (argc >= 4)
            limit = atoi(argv[3]);
        base = read_dataset(argv[1], limit);
        queries = read_dataset(argv[2], 50);
    } else {
        mt19937 rng(1);
        dataset_t all = make_groups(20050, 128, 100, rng);
        base = all;
        base.n = 20000;
        base.values.resize(base.n * base.d);
        queries.n = 50;
        queries.d = all.d;
        queries.values.assign(all.values.begin() + base.n * all.d, all.values.end());
    }
    printf("points: %zu, queries: %zu, dimensions: %zu, k = %zu\n", base.n, queries.n, base.d, k);

    metric_punned_t metric(base.d, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_tbsg_t index(metric, index_tbsg_config_t());
    chrono::steady_clock::time_point t0 = chrono::steady_clock::now();
    index.reserve(base.n);
    for (size_t i = 0; i < base.n; i++)
        index.add(i, base.row(i));
    index.build();
    double build_seconds = chrono::duration<double>(chrono::steady_clock::now() - t0).count();
    printf("build: %.2f s, memory: %.2f MB\n\n", build_seconds, index.memory_usage() / 1e6);

    vector<vector<size_t> > exact(queries.n);
    for (size_t q = 0; q < queries.n; q++)
        exact[q] = exact_neighbors(base, queries.row(q), k);

    printf("   ef | recall@%zu | query (ms)\n", k);
    size_t efs[] = {50, 64, 100, 200};
    vector<vector<default_key_t> > found;
    for (size_t a = 0; a < 4; a++) {
        index.change_expansion_search(efs[a]);
        double ms = run_queries(index, queries, k, found);
        printf("  %3zu |   %.3f    |  %.3f\n", efs[a], recall(found, exact), ms);
    }

    index.change_expansion_search(64); //comparar resultados antes y despues de cargar
    vector<vector<default_key_t> > before;
    run_queries(index, queries, k, before);
    bool saved = index.save("test_index.tbsg");
    index_tbsg_t loaded;
    bool read = loaded.load("test_index.tbsg");
    vector<vector<default_key_t> > after;
    if (read)
        run_queries(loaded, queries, k, after);
    bool same = saved && read && before == after;
    printf("\nsave: %d, load: %d, same results after loading: %d\n", (int)saved, (int)read, (int)same);
    remove("test_index.tbsg");
    if (same)
        printf("[OK]\n");
    else
        printf("[FAIL]\n");
    return 0;
}
