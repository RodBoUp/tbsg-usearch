//elegir el motor: con -DUSE_TBSG usa tbsg, sin eso usa hnsw
//dar las mismas funciones a los dos motores
#pragma once

#include <cstddef>

#ifdef USE_TBSG

#include <usearch/index_tbsg.hpp>

namespace unum {
namespace usearch {

typedef index_tbsg_t engine_t;

inline const char* engine_name() { return "TBSG"; }

inline const char* engine_extension() { return ".tbsg"; }

//crear tbsg con los parametros del plan
inline engine_t make_engine(std::size_t dimensions) {
    metric_punned_t metric(dimensions, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_tbsg_config_t config;
    return index_tbsg_t(metric, config);
}

inline void reserve_engine(engine_t& index, std::size_t n) { index.reserve(n); }

//construir el indice tbsg
inline void finish_index(engine_t& index) { index.build(); }

inline bool save_engine(engine_t const& index, const char* path) { return index.save(path); }

inline bool load_engine(engine_t& index, const char* path) { return index.load(path); }

} //namespace usearch
} //namespace unum

#else

#include <usearch/index_dense.hpp>

namespace unum {
namespace usearch {

typedef index_dense_t engine_t;

inline const char* engine_name() { return "HNSW"; }

inline const char* engine_extension() { return ".usearch"; }

//crear hnsw con connectivity 32
inline engine_t make_engine(std::size_t dimensions) {
    metric_punned_t metric(dimensions, metric_kind_t::l2sq_k, scalar_kind_t::f32_k);
    index_dense_config_t config;
    config.connectivity = 32;
    config.connectivity_base = 64;
    return index_dense_t::make(metric, config).index;
}

inline void reserve_engine(engine_t& index, std::size_t n) { index.reserve(index_limits_t(n, 1)); }

//no hacer nada: hnsw construye al agregar
inline void finish_index(engine_t&) {}

inline bool save_engine(engine_t const& index, const char* path) { return (bool)index.save(path); }

inline bool load_engine(engine_t& index, const char* path) { return (bool)index.load(path); }

} //namespace usearch
} //namespace unum

#endif
