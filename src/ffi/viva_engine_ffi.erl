%% VIVA engine FFI
%% Runs an external program and waits for everything it prints.
-module(viva_engine_ffi).
-export([run/2, is_stale/2, fail/1]).

%% stderr goes straight to the terminal; only stdout is collected.
-spec run(binary(), [binary()]) ->
    {ok, {integer(), binary()}} | {error, binary()}.
run(Program, Args) ->
    try open_port({spawn_executable, Program}, [binary, exit_status, use_stdio, hide, {args, Args}]) of
        Port -> collect(Port, [])
    catch
        error:Reason -> {error, unicode:characters_to_binary(io_lib:format("~0tp", [Reason]))}
    end.

collect(Port, Chunks) ->
    receive
        {Port, {data, Chunk}} -> collect(Port, [Chunk | Chunks]);
        {Port, {exit_status, Status}} -> {ok, {Status, iolist_to_binary(lists:reverse(Chunks))}}
    end.

%% Whether a program is older than a file it was built from. False without
%% the program: starting it gives a better error.
-spec is_stale(binary(), [binary()]) -> boolean().
is_stale(Program, Sources) ->
    Files = lists:append([filelib:wildcard(binary_to_list(S)) || S <- Sources]),
    case filelib:last_modified(Program) of
        0 -> false;
        Built -> lists:any(fun(F) -> filelib:last_modified(F) > Built end, Files)
    end.

%% Say why on stderr and stop with a status that scripts can see.
-spec fail(binary()) -> no_return().
fail(Why) ->
    io:put_chars(standard_error, [Why, $\n]),
    halt(1).
