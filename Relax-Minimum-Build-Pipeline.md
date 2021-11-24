# Relax Minimum Build Pipeline

**Authors(alphabetical): [@altanh](https://github.com/altanh), [@junrushao1994](https://github.com/junrushao1994), [@sunggg](https://github.com/sunggg), [@tqchen](https://github.com/tqchen), [@YuchenJin](https://github.com/YuchenJin), [@ZihengJiang](https://github.com/ZihengJiang)**

### Key goals

- A minimum build pipeline that maps `IRModule` → `runtime.Module`.
- The `tvm.relax.build(mod: IRmodule)` can build any `IRModule` no matter what transformations have been applied to it.
- This minimum build will enable flexible and customizable compilation pipelines without the need to hack into the core of the compiler, and allow us to explore new space.
    - For example, users can write feedback for loops in python to explore search-based customized optimization, which requires measuring the execution cost of candidates during the exploration. The custom rewrite pass is outside of the minimum build, so users can write a python script as below:

```python
# mod: input relax program (computational graph)
def search_based_opt(mod):
    while search_budget > 0 and not converge:
        new_mod = relax.transform.SomeCustomRewritePass()(mod)
    		
    	rt_mod = tvm.build(new_mod, target)
    	vm = relax.VirtualMachine(rt_mod, tvm.cpu())
    	execution_time = measure_perf(vm.run())
    return best_candidate
```
    

### Interface

```python
tvm.relax.build(mod: IRModule,
		target: Target) -> runtime.Module
```

The build API accepts two inputs: an input IRModule(mixed Relax/TIR functions) to build, the target to be built for. 
The minimum build pipeline should include passes `CallDPSRewrite`, `VMMemoryLower`, and `VMShapeLower`

### How to implement

The estimated amount of work(~ a few hundred loc)

- Since currently we have Relax VM as the only executor (in the future we might add Graph executor and AOT executor), we need to write a `VMExecutorFactory` as a wrapper class to create VM executor.
- If the input IRModule does not contain relax function, the output `runtime.Module` will only contain compiled TIR primfuncs.
- VM now takes executable and mod: `vm = relax.VirtualMachine(ex, tvm.cpu(), mod=lib)`, we need to make it to take `VMExecutorFactory` instead.
    
```python
# Naming convention in relax
# mod: IRModule
# rt_mod: runtime.Module
    
rt_mod: runtime.Module = tvm.build(mod, target)
# We still keep the following API, open for discussion:
vm = relax.VirtualMachine(rt_mod, tvm.cpu())
# new API
vm = rt_mod["create_executor"](tvm.cpu())
    
# get executable and lib
exec = rt_mod["get_exec"]
lib = rt_mod["get_lib"]
```