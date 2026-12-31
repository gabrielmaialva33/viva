-module(par_ffi).
-export([pmap/2]).
%% Ordered parallel map, 6 at a time: each Jolt world brings its own threads.
pmap(L, F) -> chunks(L, F, []).
chunks([], _, Acc) -> lists:append(lists:reverse(Acc));
chunks(L, F, Acc) ->
    {A, B} = lists:split(min(6, length(L)), L),
    Me = self(),
    Ps = [spawn_link(fun() -> Me ! {self(), F(X)} end) || X <- A],
    chunks(B, F, [[receive {P, R} -> R end || P <- Ps] | Acc]).
