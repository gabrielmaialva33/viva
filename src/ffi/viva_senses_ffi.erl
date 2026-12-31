%% VIVA Senses FFI - Shell command execution and JSON over HTTP
-module(viva_senses_ffi).
-export([run_shell/1, post_json/3, env_or/2]).

-define(CONNECT_TIMEOUT_MS, 5000).

%% POST a JSON body. Errors are viva/embodied/sense.SenseError values.
-spec post_json(binary(), binary(), pos_integer()) ->
    {ok, binary()}
    | {error, timeout | {connection_failed, binary()} | {processing_failed, binary()}}.
post_json(Url, Body, TimeoutMs) ->
    {ok, _} = application:ensure_all_started([inets, ssl]),
    Request = {binary_to_list(Url), [], "application/json", Body},
    HttpOptions = [{timeout, TimeoutMs}, {connect_timeout, ?CONNECT_TIMEOUT_MS}],
    case httpc:request(post, Request, HttpOptions, [{body_format, binary}]) of
        {ok, {{_, 200, _}, _Headers, Response}} ->
            {ok, Response};
        {ok, {{_, Status, _}, _Headers, _Response}} ->
            failure(Url, io_lib:format("HTTP ~b", [Status]));
        {error, timeout} ->
            {error, timeout};
        {error, {failed_connect, _}} ->
            {error, {connection_failed, Url}};
        {error, Reason} ->
            failure(Url, io_lib:format("~0tp", [Reason]))
    end.

failure(Url, Text) ->
    {error, {processing_failed, unicode:characters_to_binary([Url, ": ", Text])}}.

%% An environment variable, or Default when it is unset or empty.
-spec env_or(binary(), binary()) -> binary().
env_or(Name, Default) ->
    case os:getenv(binary_to_list(Name), "") of
        "" -> Default;
        Value -> unicode:characters_to_binary(Value)
    end.

%% Run shell command and return output as binary
-spec run_shell(binary()) -> binary().
run_shell(CmdBin) ->
    Cmd = binary_to_list(CmdBin),
    Result = os:cmd(Cmd),
    list_to_binary(Result).
