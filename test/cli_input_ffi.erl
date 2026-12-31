%%%-------------------------------------------------------------------
%%% @doc Test-only helper: run a function whose standard input is scripted.
%%% @end
%%%-------------------------------------------------------------------
-module(cli_input_ffi).

-export([with_replies/2, text/1, charlist/1, eof/0, failure/0]).

%% What an Erlang IO device may answer to a get_line request.
text(Line) -> Line.
charlist(Line) -> unicode:characters_to_list(Line).
eof() -> eof.
failure() -> {error, terminated}.

%% Runs Fun with a group leader that answers each get_line request with the
%% next reply. Output is discarded. The real group leader is always restored.
with_replies(Replies, Fun) ->
    Original = group_leader(),
    Device = spawn_link(fun() -> device(Replies) end),
    group_leader(Device, self()),
    try
        Fun()
    after
        group_leader(Original, self()),
        unlink(Device),
        exit(Device, kill)
    end.

device(Replies) ->
    receive
        {io_request, From, Ref, {get_line, _Encoding, _Prompt}} ->
            {Reply, Rest} = next(Replies),
            From ! {io_reply, Ref, Reply},
            device(Rest);
        {io_request, From, Ref, _Output} ->
            From ! {io_reply, Ref, ok},
            device(Replies)
    end.

%% An exhausted script is an error, so a loop that reads too far still ends.
next([]) -> {{error, script_exhausted}, []};
next([Reply | Rest]) -> {Reply, Rest}.
