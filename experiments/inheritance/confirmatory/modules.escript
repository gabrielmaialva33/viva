#!/usr/bin/env escript
%% modules.escript <bundle>: the hash of the code of every compiled package module, without the build folder that
%% Erlang writes into each file.
main([Bundle]) ->
    Files = lists:sort(filelib:wildcard("app/*/ebin/*.beam", Bundle)),
    [begin
         {ok, {_, Hash}} = beam_lib:md5(filename:join(Bundle, F)),
         io:format("~s  ~ts~n", [string:lowercase(binary:encode_hex(Hash)), F])
     end || F <- Files].
