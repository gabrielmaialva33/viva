%% VIVA Nx Check - Is an Nx/EXLA provider loaded?
%%
%% VIVA is pure Gleam and ships no Nx provider. One is an Elixir module named
%% VivaNx, on the code path together with Nx, exporting everything in
%% contract/0. Without it nx_backend.gleam computes on the CPU.

-module(viva_nx_check).
-export([available/0, refresh/0, contract/0, from_host/1, to_host/1]).

-define(PROVIDER, 'Elixir.VivaNx').

%% Cached, because every tensor operation asks.
available() ->
    case persistent_term:get(?MODULE, undefined) of
        undefined -> refresh();
        Available -> Available
    end.

%% Look for the provider again.
refresh() ->
    Available = loaded('Elixir.Nx') andalso loaded(?PROVIDER) andalso
        lists:all(
            fun({Name, Arity}) -> erlang:function_exported(?PROVIDER, Name, Arity) end,
            contract()
        ),
    persistent_term:put(?MODULE, Available),
    Available.

loaded(Module) ->
    code:ensure_loaded(Module) =:= {module, Module}.

%% Mirrors the externals at the end of nx_backend.gleam. An incomplete provider
%% is refused as a whole: calling a missing function would raise undef.
contract() ->
    [
        {init, 0},
        {set_backend, 1},
        {cuda_available, 0},
        {default_device, 0},
        {tensor_create, 2},
        {tensor_to_list, 1},
        {tensor_shape, 1},
        {backend_copy, 3},
        {backend_transfer, 1},
        {dot, 2},
        {add, 2},
        {subtract, 2},
        {multiply, 2},
        {multiply_scalar, 2},
        {transpose, 1},
        {softmax, 1},
        {softmax_axis, 2},
        {relu, 1},
        {sigmoid, 1},
        {tanh, 1},
        {gelu, 1},
        {sum_scalar, 1},
        {mean_scalar, 1},
        {variance, 1},
        {batch_forward, 4},
        {parallel_fitness_eval, 3},
        {hrr_bind, 2},
        {hrr_similarity, 2},
        {hrr_similarity_batch, 1},
        {conv2d, 5},
        {scaled_dot_product_attention, 3},
        {jit, 1},
        {jit2, 1},
        {random_uniform, 3},
        {random_normal, 3},
        {xavier_uniform, 1},
        {he_normal, 1},
        {benchmark, 2}
    ].

%% An NxTensor is either a provider tensor (an Elixir struct, so a map) or, with
%% no provider, the Gleam tensor itself (a record, so a tuple).
from_host(Tensor) -> Tensor.

to_host(Tensor) when is_tuple(Tensor) -> {ok, Tensor};
to_host(_) -> {error, nil}.
