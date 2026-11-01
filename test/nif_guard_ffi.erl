%%%-------------------------------------------------------------------
%%% @doc Test-only helper: did an Erlang module (and its NIF on_load) load?
%%% @end
%%%-------------------------------------------------------------------
-module(nif_guard_ffi).

-export([module_loaded/1]).

%% Returns true only when the module is loadable AND its on_load callback
%% (the NIF init) succeeded. A failed on_load leaves the module unloaded, so
%% every call into it would raise `undef`.
module_loaded(Name) when is_binary(Name) ->
    Module = binary_to_atom(Name, utf8),
    case code:ensure_loaded(Module) of
        {module, Module} -> true;
        {error, _} -> false
    end.
