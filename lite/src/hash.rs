//! Hash maps and sets with a fast non-cryptographic hasher (FxHash). Nothing
//! reads a `HashMap`/`HashSet` in iteration order and `IndexMap` keeps
//! insertion order whatever the hasher, so the hasher never changes output.

use std::hash::BuildHasherDefault;

pub type Fx = BuildHasherDefault<rustc_hash::FxHasher>;
pub type IndexMap<K, V> = indexmap::IndexMap<K, V, Fx>;
pub type HashMap<K, V> = std::collections::HashMap<K, V, Fx>;
pub type HashSet<T> = std::collections::HashSet<T, Fx>;
