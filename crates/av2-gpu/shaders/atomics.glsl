#extension GL_KHR_memory_scope_semantics : require

// Adds to a shared variable. The shorter form of atomicAdd asks for the scope of the
// device, which is an optional feature.
#define ADD(to, value) \
    atomicAdd(to, value, gl_ScopeWorkgroup, gl_StorageSemanticsNone, gl_SemanticsRelaxed)
