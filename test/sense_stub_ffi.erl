%%%-------------------------------------------------------------------
%%% @doc Test-only helper: a one-request HTTP server standing in for a NIM.
%%% @end
%%%-------------------------------------------------------------------
-module(sense_stub_ffi).

-export([with_server/4, with_silent_server/1, with_closed_port/2]).

%% Points the environment variable at a server that answers one request, runs
%% Fun, and returns {Result, RequestText}.
with_server(Variable, Status, Body, Fun) ->
    {ok, Listener, Url} = listen(),
    Parent = self(),
    Ref = make_ref(),
    Server = spawn_link(fun() -> Parent ! {Ref, serve(Listener, Status, Body)} end),
    try
        Result = with_env(Variable, Url, Fun),
        receive
            {Ref, Request} -> {Result, Request}
        after 5000 ->
            error(no_request_received)
        end
    after
        unlink(Server),
        exit(Server, kill),
        gen_tcp:close(Listener)
    end.

%% A server that accepts connections (in the backlog) and never answers.
with_silent_server(Fun) ->
    {ok, Listener, Url} = listen(),
    try
        Fun(Url)
    after
        gen_tcp:close(Listener)
    end.

%% Points the environment variable at a port nobody listens on.
with_closed_port(Variable, Fun) ->
    {ok, Listener, Url} = listen(),
    ok = gen_tcp:close(Listener),
    with_env(Variable, Url, Fun).

with_env(Variable, Value, Fun) ->
    Name = binary_to_list(Variable),
    Previous = os:getenv(Name),
    os:putenv(Name, binary_to_list(Value)),
    try
        Fun()
    after
        case Previous of
            false -> os:unsetenv(Name);
            _ -> os:putenv(Name, Previous)
        end
    end.

listen() ->
    Options = [binary, {active, false}, {packet, raw}, {ip, {127, 0, 0, 1}}],
    {ok, Listener} = gen_tcp:listen(0, Options),
    {ok, Port} = inet:port(Listener),
    {ok, Listener, <<"http://127.0.0.1:", (integer_to_binary(Port))/binary>>}.

serve(Listener, Status, Body) ->
    {ok, Socket} = gen_tcp:accept(Listener),
    Request = read_request(Socket, <<>>),
    ok = gen_tcp:send(Socket, [
        <<"HTTP/1.1 ">>, integer_to_binary(Status), <<" Stub\r\n">>,
        <<"content-type: application/json\r\nconnection: close\r\n">>,
        <<"content-length: ">>, integer_to_binary(byte_size(Body)), <<"\r\n\r\n">>,
        Body
    ]),
    gen_tcp:close(Socket),
    Request.

read_request(Socket, Acc) ->
    case complete(Acc) of
        true ->
            Acc;
        false ->
            {ok, Data} = gen_tcp:recv(Socket, 0, 5000),
            read_request(Socket, <<Acc/binary, Data/binary>>)
    end.

complete(Request) ->
    case binary:split(Request, <<"\r\n\r\n">>) of
        [Head, Body] ->
            {match, [Length]} = re:run(
                Head, "content-length: *([0-9]+)", [caseless, {capture, all_but_first, list}]
            ),
            byte_size(Body) >= list_to_integer(Length);
        _ ->
            false
    end.
