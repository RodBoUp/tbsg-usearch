//motor tbsg para usearch: arbol, grafo nn-descent y poda
//basado en "Tree-based Search Graph for Approximate Nearest Neighbor Search" (Fan et al., 2022)
//cambio propio: guardar siempre los vecinos mas cercanos antes de la regla de poda
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <queue>
#include <random>
#include <utility>
#include <vector>
#include <usearch/index_dense.hpp>

namespace unum {
namespace usearch {

//guardar los parametros del motor
struct index_tbsg_config_t {
    int graph_k = 32, max_degree = 64, keep_nearest = 8;
    int tree_children = 8, nn_iterations = 5, expansion_search = 64;
    double min_prob = 0.95;
};

struct index_tbsg_state_t;

//guardar las claves y distancias encontradas
struct index_tbsg_result_t {
    std::vector<default_key_t> keys;
    std::vector<float> distances;
    size_t size() const { return keys.size(); }

    //copiar el resultado como usearch
    size_t dump_to(default_key_t* out_keys, float* out_distances = nullptr) const {
        for (size_t i = 0; i < keys.size(); i++) {
            out_keys[i] = keys[i];
            if (out_distances) out_distances[i] = distances[i];
        }
        return keys.size();
    }
};

class index_tbsg_t {
  public:
    typedef index_tbsg_result_t search_result_t;
    typedef std::pair<float, int> candidate;

  private:
    metric_punned_t metric;
    index_tbsg_config_t config;
    int dim = 0;
    std::vector<float> data;
    std::vector<default_key_t> keys;
    int root = 0;
    std::vector<int> parent; //usar solo al construir
    std::vector<std::vector<int>> children; //usar solo al construir
    std::vector<std::vector<candidate>> knn; //usar solo al construir
    std::vector<std::vector<bool>> is_new; //usar solo al construir
    std::vector<size_t> offsets;
    std::vector<int> links;
    std::mt19937 rng;

  public:
    index_tbsg_t() : rng(7) {}
    index_tbsg_t(metric_punned_t m, index_tbsg_config_t c) : metric(m), config(c), dim((int)m.dimensions()), rng(7) {}

    //crear tbsg con la configuracion de usearch
    static index_tbsg_state_t make(metric_punned_t m, index_dense_config_t dense = {});

    void reserve(index_limits_t limits) { data.reserve(limits.members * dim); keys.reserve(limits.members); }
    void add(default_key_t key, const float* v) { data.insert(data.end(), v, v + dim); keys.push_back(key); }

    size_t size() const { return keys.size(); }
    size_t dimensions() const { return dim; }
    void change_expansion_search(size_t ef) { config.expansion_search = (int)ef; }

    //construir el arbol, el grafo y la poda
    void build() {
        int n = size();
        parent.assign(n, 0);
        children.assign(n, std::vector<int>());
        std::vector<int> points;
        for (int i = 1; i < n; i++) points.push_back(i);
        build_tree(root, points);
        build_graph();
        prune_graph();
        parent.clear(); parent.shrink_to_fit(); //liberar lo temporal
        children.clear(); children.shrink_to_fit();
        knn.clear(); knn.shrink_to_fit();
        is_new.clear(); is_new.shrink_to_fit();
    }

    //buscar los k vecinos mas cercanos desde la raiz
    search_result_t search(const float* query, size_t k) const {
        search_result_t result;
        if (offsets.empty()) return result; //no buscar sin construir
        int ef = std::max(config.expansion_search, (int)k);
        std::vector<candidate> best = search_graph(query, ef);
        for (int i = 0; i < (int)best.size() && i < (int)k; i++) {
            result.keys.push_back(keys[best[i].second]);
            result.distances.push_back(best[i].first);
        }
        return result;
    }

    //guardar el indice en un archivo
    bool save(const char* path) const {
        if (offsets.empty()) return false; //no guardar sin construir
        FILE* file = fopen(path, "wb");
        if (!file) return false;
        long long n = size(), d = dim, m = links.size();
        bool ok = write_bytes(file, &n, 8) && write_bytes(file, &d, 8) && write_bytes(file, &m, 8);
        ok = ok && write_bytes(file, &config, sizeof(config)) && write_bytes(file, &root, sizeof(root));
        ok = ok && write_bytes(file, data.data(), n * d * sizeof(float));
        ok = ok && write_bytes(file, keys.data(), n * sizeof(default_key_t));
        ok = ok && write_bytes(file, offsets.data(), (n + 1) * sizeof(size_t));
        ok = ok && write_bytes(file, links.data(), m * sizeof(int));
        fclose(file);
        return ok;
    }

    //cargar el indice de un archivo en el mismo orden
    bool load(const char* path) {
        FILE* file = fopen(path, "rb");
        if (!file) return false;
        long long n = 0, d = 0, m = 0;
        bool ok = read_bytes(file, &n, 8) && read_bytes(file, &d, 8) && read_bytes(file, &m, 8);
        ok = ok && read_bytes(file, &config, sizeof(config)) && read_bytes(file, &root, sizeof(root));
        dim = d;
        metric = metric_punned_t(dim, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
        data.resize(n * d); //reservar espacio antes de leer
        keys.resize(n);
        offsets.resize(n + 1);
        links.resize(m);
        ok = ok && read_bytes(file, data.data(), n * d * sizeof(float));
        ok = ok && read_bytes(file, keys.data(), n * sizeof(default_key_t));
        ok = ok && read_bytes(file, offsets.data(), (n + 1) * sizeof(size_t));
        ok = ok && read_bytes(file, links.data(), m * sizeof(int));
        fclose(file);
        return ok;
    }

    //calcular la memoria usada por el indice
    size_t memory_usage() const {
        size_t bytes = data.capacity() * sizeof(float);
        bytes += keys.capacity() * sizeof(default_key_t);
        bytes += offsets.capacity() * sizeof(size_t);
        bytes += links.capacity() * sizeof(int);
        return bytes;
    }

  private:
    const float* point(int i) const { return &data[(size_t)i * dim]; }

    //calcular la distancia l2 con la metrica de usearch
    float distance(const float* a, const float* b) const { return metric((const byte_t*)a, (const byte_t*)b); }
    float dist(int a, int b) const { return distance(point(a), point(b)); }

    //-------1_arbol-------

    //elegir hijos lejanos entre si y repartir los puntos al hijo mas cercano
    void split(int center, std::vector<int>& points, std::vector<int>& kids, std::vector<std::vector<int>>& groups) const {
        int count = std::min(config.tree_children, (int)points.size());
        std::vector<float> nearest(points.size());
        std::vector<int> owner(points.size(), 0);
        for (int i = 0; i < (int)points.size(); i++) nearest[i] = dist(points[i], center);
        while ((int)kids.size() < count) {
            int farthest = std::max_element(nearest.begin(), nearest.end()) - nearest.begin();
            kids.push_back(points[farthest]);
            for (int i = 0; i < (int)points.size(); i++) {
                float d = dist(points[i], points[farthest]);
                if (kids.size() == 1 || d < nearest[i]) {
                    nearest[i] = d;
                    owner[i] = kids.size() - 1;
                }
            }
            nearest[farthest] = -1; //marcar como elegido
        }
        groups.assign(kids.size(), std::vector<int>());
        for (int i = 0; i < (int)points.size(); i++)
            if (nearest[i] >= 0) groups[owner[i]].push_back(points[i]);
    }

    //construir el arbol de forma recursiva
    void build_tree(int center, std::vector<int>& points) {
        if (points.empty()) return;
        std::vector<int> kids;
        std::vector<std::vector<int>> groups;
        split(center, points, kids, groups);
        points.clear(); points.shrink_to_fit(); //liberar antes de bajar
        for (int h = 0; h < (int)kids.size(); h++) {
            parent[kids[h]] = center;
            children[center].push_back(kids[h]);
            build_tree(kids[h], groups[h]);
        }
    }

    //-------2_graf nndescent-------

    //meter b en la lista ordenada de vecinos de a
    int update(int a, int b, float d) {
        std::vector<candidate>& neighbors = knn[a];
        if (a == b || d >= neighbors.back().first) return 0;
        for (int i = 0; i < (int)neighbors.size(); i++)
            if (neighbors[i].second == b) return 0;
        int pos = neighbors.size() - 1;
        while (pos > 0 && neighbors[pos - 1].first > d) {
            neighbors[pos] = neighbors[pos - 1];
            is_new[a][pos] = is_new[a][pos - 1];
            pos--;
        }
        neighbors[pos] = candidate(d, b);
        is_new[a][pos] = true;
        return 1;
    }

    //comparar dos puntos y actualizar a los dos
    int join(int a, int b) {
        float d = dist(a, b);
        return update(a, b, d) + update(b, a, d);
    }

    //iniciar los vecinos con el arbol y al azar
    void init_graph() {
        int n = size(), k = config.graph_k;
        knn.assign(n, std::vector<candidate>());
        is_new.assign(n, std::vector<bool>(k, true));
        std::uniform_int_distribution<int> random_point(0, n - 1);
        for (int i = 0; i < n; i++) {
            std::vector<int> c = children[i];
            if (i != root) c.push_back(parent[i]);
            while ((int)c.size() < 2 * k) c.push_back(random_point(rng));
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end()), c.end());
            for (int t = 0; t < (int)c.size(); t++)
                if (c[t] != i) knn[i].push_back(candidate(dist(i, c[t]), c[t]));
            std::sort(knn[i].begin(), knn[i].end());
            while ((int)knn[i].size() < k) //rellenar si hay pocos puntos
                knn[i].push_back(candidate(std::numeric_limits<float>::max(), knn[i][0].second));
            knn[i].resize(k);
        }
    }

    //mejorar los vecinos comparando vecinos de vecinos
    void build_graph() {
        init_graph();
        int n = size(), k = config.graph_k, sample = k / 2;
        for (int it = 0; it < config.nn_iterations; it++) {
            std::vector<std::vector<int>> news(n), olds(n), new_rev(n), old_rev(n);
            for (int i = 0; i < n; i++) { //separar vecinos nuevos y viejos
                for (int j = 0; j < k; j++) {
                    int v = knn[i][j].second;
                    if (is_new[i][j] && (int)news[i].size() < sample) {
                        news[i].push_back(v);
                        new_rev[v].push_back(i);
                        is_new[i][j] = false;
                    } else if (!is_new[i][j]) {
                        olds[i].push_back(v);
                        old_rev[v].push_back(i);
                    }
                }
            }
            long long changes = 0;
            for (int i = 0; i < n; i++) {
                std::shuffle(new_rev[i].begin(), new_rev[i].end(), rng); //agregar vecinos inversos
                std::shuffle(old_rev[i].begin(), old_rev[i].end(), rng);
                for (int t = 0; t < (int)new_rev[i].size() && t < sample; t++) news[i].push_back(new_rev[i][t]);
                for (int t = 0; t < (int)old_rev[i].size() && t < sample; t++) olds[i].push_back(old_rev[i][t]);
                for (int a = 0; a < (int)news[i].size(); a++) {
                    for (int b = a + 1; b < (int)news[i].size(); b++) //nuevo con nuevo
                        changes += join(news[i][a], news[i][b]);
                    for (int b = 0; b < (int)olds[i].size(); b++) //nuevo con viejo
                        changes += join(news[i][a], olds[i][b]);
                }
            }
            if (changes < 0.001 * n * k) break;
        }
    }

    //-------3_poda-------

    static double clamp_cosine(double x) { return std::max(-1.0, std::min(1.0, x)); }

    //calcular la probabilidad de la regla de poda del paper
    static double min_probability(double se, double sv, double ve) {
        if (se < 1e-12 || sv < 1e-12 || ve < 1e-12) return 1.0;
        double alpha = std::acos(clamp_cosine((se * se + sv * sv - ve * ve) / (2 * se * sv)));
        double theta = std::acos(clamp_cosine((se * se + ve * ve - sv * sv) / (2 * se * ve)));
        double den = 2 * std::sin(alpha + theta);
        double arg = 0.75;
        if (den >= 1e-9) arg = std::sin(2 * alpha + theta) / den;
        return 1.0 - std::acos(clamp_cosine(arg)) / 3.14159265358979323846;
    }

    bool is_tree_edge(int a, int b) const {
        if (a != root && parent[a] == b) return true;
        return b != root && parent[b] == a;
    }

    //guardar el arbol, los mas cercanos y lo que la regla no borra
    std::vector<int> prune_point(int s) const {
        std::vector<int> kept = children[s];
        if (s != root) kept.push_back(parent[s]);
        int free_edges = 0;
        for (int t = 0; t < (int)knn[s].size() && free_edges < config.max_degree / 2; t++) {
            int e = knn[s][t].second;
            if (e == s || std::find(kept.begin(), kept.end(), e) != kept.end()) continue;
            double se = std::sqrt((double)knn[s][t].first);
            bool redundant = false;
            for (int r = 0; r < (int)kept.size() && !redundant && free_edges >= config.keep_nearest; r++) {
                double ve = std::sqrt((double)dist(kept[r], e));
                if (ve < se && min_probability(se, std::sqrt((double)dist(s, kept[r])), ve) > config.min_prob)
                    redundant = true;
            }
            if (!redundant) {
                kept.push_back(e);
                free_edges++;
            }
        }
        return kept;
    }

    //dejar max_degree vecinos dando prioridad al arbol
    void limit_degree(int s, std::vector<int>& adj) const {
        std::vector<candidate> sorted;
        for (int t = 0; t < (int)adj.size(); t++) {
            float d = dist(s, adj[t]);
            if (is_tree_edge(s, adj[t])) d = -1;
            sorted.push_back(candidate(d, adj[t]));
        }
        std::sort(sorted.begin(), sorted.end());
        adj.resize(config.max_degree);
        for (int t = 0; t < config.max_degree; t++) adj[t] = sorted[t].second;
    }

    //podar, agregar aristas inversas, limitar el grado y compactar
    void prune_graph() {
        int n = size();
        std::vector<std::vector<int>> both(n);
        for (int s = 0; s < n; s++) {
            std::vector<int> kept = prune_point(s);
            for (int t = 0; t < (int)kept.size(); t++) {
                both[s].push_back(kept[t]);
                both[kept[t]].push_back(s);
            }
        }
        offsets.assign(n + 1, 0);
        links.clear();
        for (int s = 0; s < n; s++) {
            std::vector<int>& adj = both[s];
            std::sort(adj.begin(), adj.end());
            adj.erase(std::unique(adj.begin(), adj.end()), adj.end());
            if ((int)adj.size() > config.max_degree) limit_degree(s, adj);
            offsets[s + 1] = offsets[s] + adj.size();
            links.insert(links.end(), adj.begin(), adj.end());
        }
    }

    //-------4_busqueda-------

    //recorrer el grafo desde la raiz guardando los ef mejores
    std::vector<candidate> search_graph(const float* query, int ef) const {
        std::vector<bool> visited(size(), false);
        std::priority_queue<candidate, std::vector<candidate>, std::greater<candidate>> candidates; //sacar primero el mas cercano
        std::priority_queue<candidate> best; //sacar primero el mas lejano
        candidate start(distance(query, point(root)), root);
        candidates.push(start);
        best.push(start);
        visited[root] = true;
        while (!candidates.empty()) {
            candidate c = candidates.top();
            if ((int)best.size() >= ef && c.first > best.top().first) //parar si ya no hay mejores
                break;
            candidates.pop();
            for (size_t j = offsets[c.second]; j < offsets[c.second + 1]; j++) {
                int v = links[j];
                if (visited[v]) continue;
                visited[v] = true;
                float d = distance(query, point(v));
                if ((int)best.size() < ef || d < best.top().first) {
                    candidates.push(candidate(d, v));
                    best.push(candidate(d, v));
                    if ((int)best.size() > ef) best.pop();
                }
            }
        }
        std::vector<candidate> result;
        while (!best.empty()) {
            result.push_back(best.top());
            best.pop();
        }
        std::reverse(result.begin(), result.end());
        return result;
    }

    //-------5_archivos-------

    static bool write_bytes(FILE* file, const void* p, size_t bytes) { return fwrite(p, 1, bytes, file) == bytes; }
    static bool read_bytes(FILE* file, void* p, size_t bytes) { return fread(p, 1, bytes, file) == bytes; }
};

struct index_tbsg_state_t {
    index_tbsg_t index;
};

//usar connectivity como k del grafo y connectivity_base como grado maximo
inline index_tbsg_state_t index_tbsg_t::make(metric_punned_t m, index_dense_config_t dense) {
    index_tbsg_config_t c;
    if (dense.connectivity > 0) c.graph_k = (int)dense.connectivity;
    if (dense.connectivity_base > 0) c.max_degree = (int)dense.connectivity_base;
    if (dense.expansion_search > 0) c.expansion_search = (int)dense.expansion_search;
    index_tbsg_state_t result;
    result.index = index_tbsg_t(m, c);
    return result;
}

#ifdef USE_TBSG
using index_dense_t = index_tbsg_t; //con -DUSE_TBSG el indice de usearch es tbsg
#endif

} //namespace usearch
} //namespace unum
