%%%-------------------------------------------------------------------
%%% @doc Test-only helper: load a throwaway `Elixir.VivaNx` provider.
%%%
%%% The provider does no maths. It only shows whether the bridge calls it.
%%% @end
%%%-------------------------------------------------------------------
-module(nx_provider_ffi).

-export([with_complete_provider/1, with_partial_provider/1]).

with_complete_provider(Fun) ->
    with_provider(viva_nx_check:contract(), Fun).

%% Like the Elixir module removed in a2ef936, which had conv2d/3, not conv2d/5.
with_partial_provider(Fun) ->
    with_provider(viva_nx_check:contract() -- [{conv2d, 5}], Fun).

with_provider(Exports, Fun) ->
    Modules = [{'Elixir.Nx', []}, {'Elixir.VivaNx', Exports}],
    [load(Module, Functions) || {Module, Functions} <- Modules],
    try
        Fun()
    after
        [unload(Module) || {Module, _} <- Modules],
        viva_nx_check:refresh()
    end.

load(Module, Functions) ->
    Forms =
        [{attribute, 1, module, Module}, {attribute, 1, export, Functions}]
        ++ [function(Name, Arity) || {Name, Arity} <- Functions],
    {ok, Module, Binary} = compile:forms(Forms, []),
    {module, Module} = code:load_binary(Module, "nx_provider_ffi", Binary),
    ok.

unload(Module) ->
    code:purge(Module),
    code:delete(Module),
    code:purge(Module).

function(Name, Arity) ->
    Args = [{var, 1, '_'} || _ <- lists:seq(1, Arity)],
    Body = erl_parse:abstract(reply(Name), 1),
    {function, 1, Name, Arity, [{clause, 1, Args, [], [Body]}]}.

reply(init) -> true;
reply(cuda_available) -> true;
reply(default_device) -> <<"cuda:0">>;
reply(sum_scalar) -> 42.0;
reply(_) -> nil.
