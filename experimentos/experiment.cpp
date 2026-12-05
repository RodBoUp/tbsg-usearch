//uso: experiment_hnsw|experiment_tbsg build|benchmark|search|info dataset [...]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <usearch/index_dense.hpp>

using namespace std;
using namespace unum::usearch;

typedef chrono::steady_clock steady_clock_t;

#ifdef USE_TBSG
const char* engine_name() { return "TBSG"; }
const char* engine_extension() { return ".tbsg"; }
#else
const char* engine_name() { return "HNSW"; }
const char* engine_extension() { return ".usearch"; }
#endif

index_dense_t make_index(size_t dimensions) {
    metric_punned_t metric(dimensions, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_config_t config;
    config.connectivity = 32;
    config.connectivity_base = 64;
    return index_dense_t::make(metric, config).index;
}

struct dataset_t {
    size_t n = 0;
    size_t d = 0;
    vector<float> values;
    const float* row(size_t i) const { return &values[i * d]; }
};

dataset_t read_dataset(string const& path, size_t limit) {
    dataset_t data;
    FILE* file = fopen(path.c_str(), "rb");
    if (!file) {
        printf("cannot open %s\n", path.c_str());
        exit(1);
    }
    int header[2];
    if (fread(header, 4, 2, file) != 2) {
        printf("empty file %s\n", path.c_str());
        exit(1);
    }
    data.n = header[0];
    data.d = header[1];
    if (limit > 0 && limit < data.n)
        data.n = limit;
    data.values.resize(data.n * data.d);
    if (fread(data.values.data(), 4, data.values.size(), file) != data.values.size()) {
        printf("incomplete file %s\n", path.c_str());
        exit(1);
    }
    fclose(file);
    return data;
}

double seconds_since(steady_clock_t::time_point start) { return chrono::duration<double>(steady_clock_t::now() - start).count(); }

string base_path(string const& dataset) { return "datos/" + dataset + "/base.bin"; }

string queries_path(string const& dataset) { return "datos/" + dataset + "/consultas.bin"; }

string index_path(string const& dataset) { return "indices/" + dataset + engine_extension(); }

vector<default_key_t> exact_neighbors(dataset_t const& base, const float* query, size_t k) {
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
    vector<default_key_t> result;
    for (size_t t = 0; t < k; t++)
        result.push_back(all[t].second);
    return result;
}

double recall(vector<default_key_t> const& found, vector<default_key_t> const& exact) {
    size_t hits = 0;
    for (size_t t = 0; t < found.size(); t++)
        hits += count(exact.begin(), exact.end(), found[t]);
    return hits / (double)exact.size();
}

double build_index(index_dense_t& index, dataset_t const& base) {
    steady_clock_t::time_point start = steady_clock_t::now();
    index.reserve(index_limits_t(base.n, 1));
    for (size_t i = 0; i < base.n; i++)
        index.add(i, base.row(i));
#ifdef USE_TBSG
    index.build(); //tbsg construye al final
#endif
    return seconds_since(start);
}

void load_index(index_dense_t& index, string const& dataset) {
    if (!index.load(index_path(dataset).c_str())) {
        printf("cannot load %s; run the build mode first\n", index_path(dataset).c_str());
        exit(1);
    }
}

void run_build(string const& dataset, size_t limit) {
    dataset_t base = read_dataset(base_path(dataset), limit);
    index_dense_t index = make_index(base.d);
    printf("%s: building with %zu points of %zu dimensions\n", engine_name(), base.n, base.d);
    double seconds = build_index(index, base);
    printf("indexing time: %.2f s, memory: %.1f MB\n", seconds, index.memory_usage() / 1e6);
    if (index.save(index_path(dataset).c_str()))
        printf("saved in %s\n", index_path(dataset).c_str());
    else
        printf("cannot save %s (does the indices folder exist?)\n", index_path(dataset).c_str());
}

void run_benchmark(string const& dataset, size_t limit) {
    size_t k = 50;
    dataset_t base = read_dataset(base_path(dataset), limit);
    dataset_t queries = read_dataset(queries_path(dataset), 50);
    index_dense_t index = make_index(base.d);
    printf("%s on %s: %zu points, %zu queries, %zu dimensions, K = %zu\n", engine_name(), dataset.c_str(), base.n,
           queries.n, base.d, k);
    double build_seconds = build_index(index, base);
    printf("indexing time: %.2f s, memory: %.1f MB\n", build_seconds, index.memory_usage() / 1e6);
    index.save(index_path(dataset).c_str());

    vector<vector<default_key_t> > exact(queries.n);
    for (size_t q = 0; q < queries.n; q++)
        exact[q] = exact_neighbors(base, queries.row(q), k);

    string csv_path = "resultados/" + dataset + "_" + engine_name() + ".csv";
    FILE* csv = fopen(csv_path.c_str(), "w");
    if (csv)
        fprintf(csv, "dataset,method,points,ef,recall,indexing_s,query_ms,memory_mb\n");

    printf("\n   ef | recall@%zu | average query (ms)\n", k);
    size_t efs[] = {50, 64, 100, 200};
    for (size_t a = 0; a < 4; a++) {
        index.change_expansion_search(efs[a]);
        index.search(queries.row(0), k); //warm-up
        vector<vector<default_key_t> > found(queries.n, vector<default_key_t>(k));
        steady_clock_t::time_point start = steady_clock_t::now(); //medir solo consultas
        for (size_t q = 0; q < queries.n; q++) {
            index_dense_t::search_result_t result = index.search(queries.row(q), k);
            found[q].resize(result.dump_to(found[q].data()));
        }
        double query_ms = 1000 * seconds_since(start) / queries.n;
        double total = 0;
        for (size_t q = 0; q < queries.n; q++)
            total += recall(found[q], exact[q]);
        double average_recall = total / queries.n;
        printf("  %3zu |   %.3f    |  %.3f\n", efs[a], average_recall, query_ms);
        if (csv)
            fprintf(csv, "%s,USearch + %s,%zu,%zu,%.4f,%.2f,%.4f,%.1f\n", dataset.c_str(), engine_name(), base.n, efs[a],
                    average_recall, build_seconds, query_ms, index.memory_usage() / 1e6);
    }
    if (csv) {
        fclose(csv);
        printf("\nresults saved in %s\n", csv_path.c_str());
    }
}

void run_search(string const& dataset, size_t query_id, size_t k, size_t ef) {
    dataset_t queries = read_dataset(queries_path(dataset), 0);
    if (query_id >= queries.n) {
        printf("the query must be between 0 and %zu\n", queries.n - 1);
        exit(1);
    }
    index_dense_t index = make_index(queries.d);
    load_index(index, dataset);
    index.change_expansion_search(ef);

    vector<default_key_t> keys(k);
    vector<float> distances(k);
    steady_clock_t::time_point start = steady_clock_t::now();
    index_dense_t::search_result_t result = index.search(queries.row(query_id), k);
    size_t found = result.dump_to(keys.data(), distances.data());
    double ms = 1000 * seconds_since(start);
    keys.resize(found);

    printf("%s, query %zu, K = %zu, ef = %zu: %.3f ms\n", engine_name(), query_id, k, ef, ms);
    for (size_t t = 0; t < found; t++)
        printf("  %2zu. key %8llu  distance %.1f\n", t + 1, (unsigned long long)keys[t], distances[t]);

    dataset_t base = read_dataset(base_path(dataset), index.size()); //recall fuera del tiempo
    printf("recall@%zu of this query: %.3f\n", k, recall(keys, exact_neighbors(base, queries.row(query_id), k)));
}

void run_info(string const& dataset) {
    dataset_t queries = read_dataset(queries_path(dataset), 1);
    index_dense_t index = make_index(queries.d);
    load_index(index, dataset);
    printf("method: USearch + %s\n", engine_name());
    printf("file: %s\n", index_path(dataset).c_str());
    printf("points: %zu, dimensions: %zu\n", index.size(), queries.d);
    printf("memory: %.1f MB\n", index.memory_usage() / 1e6);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        printf("usage: %s build|benchmark|search|info dataset [...]\n", argv[0]);
        return 1;
    }
    string mode = argv[1];
    string dataset = argv[2];
    if (mode == "build" || mode == "benchmark") {
        size_t limit = 0;
        if (argc >= 4)
            limit = atoi(argv[3]);
        if (mode == "build")
            run_build(dataset, limit);
        else
            run_benchmark(dataset, limit);
    } else if (mode == "search" && argc >= 4) {
        size_t k = 50;
        size_t ef = 64;
        if (argc >= 5)
            k = atoi(argv[4]);
        if (argc >= 6)
            ef = atoi(argv[5]);
        run_search(dataset, atoi(argv[3]), k, ef);
    } else if (mode == "info") {
        run_info(dataset);
    } else {
        printf("unknown mode or missing arguments\n");
        return 1;
    }
    return 0;
}
