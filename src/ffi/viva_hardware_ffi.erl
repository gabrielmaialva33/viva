%% VIVA Hardware FFI - Serial Port Communication
%% Real implementation using Erlang ports for Arduino/ESP32

-module(viva_hardware_ffi).

-include_lib("kernel/include/file.hrl").
-export([open_serial_port/2, configure_serial/2, port_event/2, port_command/2, close_port/1]).
-compile({no_auto_import, [port_command/2]}).

open_serial_port(Device, Baud) ->
    case {file:read_file_info(Device), os:find_executable("bash"),
          os:find_executable("cat"), os:find_executable("stty")} of
        {{ok, #file_info{type = device}}, Bash, Cat, Stty}
          when Bash =/= false, Cat =/= false, Stty =/= false ->
            Args = ["-c", relay_script(), "viva-serial", Device, Cat, Stty | serial_args(Baud)],
            try open_port({spawn_executable, Bash}, [binary, exit_status, {args, Args}]) of
                Port -> await_ready(Port)
            catch
                error:Reason -> port_error(Reason)
            end;
        _ ->
            {error, <<"Serial device or relay tools unavailable">>}
    end.

relay_script() ->
    "exec 3<>\"$1\" || exit 1; "
    "exec 4<&0; "
    "cat=$2; stty=$3; shift 3; "
    "\"$stty\" \"$@\" <&3 2>/dev/null || exit 1; "
    "printf '\\000'; "
    "IFS= read -r -n 1 ready || exit 1; "
    "\"$cat\" <&3 & reader=$!; "
    "\"$cat\" <&4 >&3 & writer=$!; "
    "wait -n \"$reader\" \"$writer\"; "
    "kill \"$reader\" \"$writer\" 2>/dev/null; "
    "wait".

await_ready(Port) ->
    receive
        {Port, {data, <<0>>}} ->
            case port_command(Port, <<"1">>) of
                true -> {ok, Port};
                false -> close_port(Port), port_error(start_failed)
            end;
        {Port, {exit_status, Status}} ->
            port_error({relay_exit, Status});
        {'EXIT', Port, Reason} ->
            port_error(Reason)
    after 1000 ->
        close_port(Port),
        port_error(relay_timeout)
    end.

configure_serial(Device, Baud) ->
    case os:find_executable("stty") of
        false -> port_error(stty_unavailable);
        Stty ->
            try open_port({spawn_executable, Stty},
                          [binary, exit_status, {args, ["-F", Device | serial_args(Baud)]}]) of
                Port -> await_configuration(Port)
            catch
                error:Reason -> port_error(Reason)
            end
    end.

await_configuration(Port) ->
    receive
        {Port, {exit_status, 0}} -> ok;
        {Port, {exit_status, Status}} -> port_error({stty_exit, Status})
    after 1000 ->
        close_port(Port),
        port_error(stty_timeout)
    end.

serial_args(Baud) ->
    [integer_to_list(Baud), "raw", "-echo", "cs8", "-cstopb", "-parenb"].

port_event(_, {Port, {data, Data}}) when is_port(Port), is_binary(Data) ->
    {data, Port, Data};
port_event(_, {Port, {exit_status, _}}) when is_port(Port) ->
    {closed, Port};
port_event(_, {'EXIT', Port, _}) when is_port(Port) ->
    {closed, Port};
port_event(Parent, {'EXIT', Parent, Reason}) when Reason =/= normal ->
    exit(Reason);
port_event(_, _) ->
    ignore.

port_command(Port, Data) ->
    try erlang:port_command(Port, Data, [nosuspend])
    catch error:badarg -> false
    end.

close_port(Port) ->
    try erlang:port_close(Port)
    catch error:badarg -> false
    end.

port_error(Reason) ->
    {error, iolist_to_binary(io_lib:format("~p", [Reason]))}.
