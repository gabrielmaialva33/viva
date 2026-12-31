-module(hardware_test_ffi).
-export([with_serial_peer/1, exchange/2]).
-export([serial_target/1, with_poll_trace/2, next_poll_event/0]).

with_serial_peer(Test) ->
    Python = os:find_executable("python3"),
    Peer = open_port({spawn_executable, Python},
                     [binary, {packet, 2}, exit_status, {args, ["-c", peer_script()]}]),
    try Test(Peer, response(Peer))
    after
        try erlang:port_close(Peer)
        catch error:badarg -> ok
        end
    end.

exchange(Peer, Command) ->
    true = erlang:port_command(Peer, Command),
    response(Peer).

serial_target(Device) ->
    {ok, Target} = file:read_link(Device),
    list_to_binary(Target).

with_poll_trace(Pid, Test) ->
    {module, viva_serial_ffi} = code:ensure_loaded(viva_serial_ffi),
    Session = trace:session_create(body_polling, self(), []),
    try
        1 = trace:function(Session, {viva_serial_ffi, read_line_port, 2},
                           [{'_', [], [{return_trace}]}], [global]),
        1 = trace:function(Session, {'gleam@erlang@process', send_after, 3},
                           [{['_', '_', poll_serial], [], []}], [global]),
        1 = trace:process(Session, Pid, true, [call]),
        Test()
    after
        trace:session_destroy(Session)
    end.

next_poll_event() ->
    receive
        {trace, _, call, {viva_serial_ffi, read_line_port, [_, Timeout]}} ->
            {read_started, Timeout};
        {trace, _, return_from, {viva_serial_ffi, read_line_port, 2}, Line} ->
            {read_finished, Line};
        {trace, _, call, {'gleam@erlang@process', send_after, [_, Delay, poll_serial]}} ->
            {scheduled, Delay}
    after 4000 ->
        error(body_poll_trace_timeout)
    end.

response(Peer) ->
    receive
        {Peer, {data, Bytes}} -> Bytes;
        {Peer, {exit_status, Status}} -> error({serial_peer_exit, Status})
    after 1500 ->
        error(serial_peer_timeout)
    end.

peer_script() ->
    "import os, pty, select, sys, tempfile\n"
    "stream = sys.stdin.buffer\n"
    "def reply(data):\n"
    "    sys.stdout.buffer.write(len(data).to_bytes(2, 'big') + data)\n"
    "    sys.stdout.buffer.flush()\n"
    "with tempfile.TemporaryDirectory() as directory:\n"
    "    device = directory + '/test serial'\n"
    "    master, slave = pty.openpty()\n"
    "    os.symlink(os.ttyname(slave), device)\n"
    "    reply(os.fsencode(device))\n"
    "    while size := stream.read(2):\n"
    "        command, *args = stream.read(int.from_bytes(size, 'big'))\n"
    "        if command == 1:\n"
    "            data = b''\n"
    "            while len(data) < len(args) and select.select([master], [], [], 1)[0]:\n"
    "                data += os.read(master, len(args) - len(data))\n"
    "            reply(data)\n"
    "        elif command == 2:\n"
    "            os.write(master, bytes(args))\n"
    "            reply(b'')\n"
    "        elif command == 3:\n"
    "            new_master, new_slave = pty.openpty()\n"
    "            os.symlink(os.ttyname(new_slave), device + '.next')\n"
    "            os.replace(device + '.next', device)\n"
    "            os.close(master)\n"
    "            os.close(slave)\n"
    "            master, slave = new_master, new_slave\n"
    "            reply(b'')\n".
