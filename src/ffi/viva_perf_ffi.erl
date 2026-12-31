%% VIVA Performance FFI
%% Erlang helper functions for process performance metrics
-module(viva_perf_ffi).
-export([get_reductions/0, get_heap_size/0, get_gc_count/0, monotonic_time_micro/0,
         scheduler_usage/1]).

%% Get monotonic time in microseconds
monotonic_time_micro() ->
    erlang:monotonic_time(microsecond).

%% Get current process reductions (work units)
get_reductions() ->
    {reductions, R} = erlang:process_info(self(), reductions),
    R.

%% Get current process heap size in words
get_heap_size() ->
    {heap_size, H} = erlang:process_info(self(), heap_size),
    H.

%% Get number of GC collections for current process
get_gc_count() ->
    {garbage_collection, GCInfo} = erlang:process_info(self(), garbage_collection),
    proplists:get_value(minor_gcs, GCInfo, 0).

%% Busy share (0.0 to 1.0) of the normal schedulers over the next Ms milliseconds.
%% The VM counts scheduler_wall_time users per process and drops them on exit, so a
%% disposable process never changes the flag for the caller or for concurrent readers.
scheduler_usage(Ms) ->
    {Pid, Ref} = spawn_monitor(fun() ->
        _ = erlang:system_flag(scheduler_wall_time, true),
        {Active0, Total0} = scheduler_time(),
        receive after Ms -> ok end,
        {Active1, Total1} = scheduler_time(),
        exit({usage, (Active1 - Active0) / (Total1 - Total0)})
    end),
    receive
        {'DOWN', Ref, process, Pid, {usage, Usage}} -> Usage
    end.

%% Dirty schedulers have higher ids and are left out.
scheduler_time() ->
    Normal = erlang:system_info(schedulers),
    lists:foldl(fun({_, Active, Total}, {ActiveSum, TotalSum}) ->
        {ActiveSum + Active, TotalSum + Total}
    end, {0, 0}, [T || T <- erlang:statistics(scheduler_wall_time), element(1, T) =< Normal]).
