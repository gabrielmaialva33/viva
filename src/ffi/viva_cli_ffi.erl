%% VIVA CLI FFI
%% Console input for the interactive commands
-module(viva_cli_ffi).
-export([read_line/1]).

%% io:get_line answers with bare text, eof or {error, Reason}. Gleam needs a
%% Result(String, InputError). Text is a binary only when the device is in
%% binary mode, as `gleam run` sets it; otherwise it is a charlist.
-spec read_line(binary()) ->
    {ok, binary()} | {error, end_of_input | {read_failed, binary()}}.
read_line(Prompt) ->
    case io:get_line(Prompt) of
        eof -> {error, end_of_input};
        {error, Reason} -> read_failed(Reason);
        Line ->
            case unicode:characters_to_binary(Line) of
                Text when is_binary(Text) -> {ok, Text};
                _ -> read_failed(invalid_unicode)
            end
    end.

read_failed(Reason) ->
    {error, {read_failed, unicode:characters_to_binary(io_lib:format("~0tp", [Reason]))}}.
