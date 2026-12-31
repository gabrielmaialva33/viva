#!/usr/bin/env escript
%% analyze.escript <margin | none> <seeds.csv> <folder with the compiled packages>
%% The means, contrasts and equivalence rows of the experiment's own code, from
%% values measured before. Erlang because the CSV must go through the same
%% functions as `gleam run -- inheritance`.
main([Margin, File, Packages]) ->
    [true = code:add_patha(D) || D <- filelib:wildcard(Packages ++ "/*/ebin")],
    {ok, Text} = file:read_file(File),
    [<<"seed,world,arm,metric,value">> | Lines] = binary:split(Text, <<"\n">>, [global, trim]),
    Results = runs([binary:split(L, <<",">>, [global]) || L <- Lines], []),
    Rows = 'viva@experiments@inheritance':rows(Results),
    Verdicts = case Margin of
        "none" -> [];
        _ -> 'viva@experiments@inheritance':equivalence_rows(Results, list_to_float(Margin))
    end,
    [io:format("~ts~n", [R]) || R <- Rows ++ Verdicts].

%% The statistics never read the modules of a run.
%% Lines of one seed and condition are together, in the order of the metrics.
runs([], Done) -> lists:reverse(Done);
runs([[Seed, World, Arm | _] | _] = Lines, Done) ->
    {Own, Rest} = lists:splitwith(fun([S, W, A | _]) -> {S, W, A} =:= {Seed, World, Arm} end, Lines),
    Metrics = [{M, number(V)} || [_, _, _, M, V] <- Own],
    Condition = {condition, World =:= <<"swapped">>, arm(Arm)},
    Run = {run, binary_to_integer(Seed), modules_unused, Metrics},
    runs(Rest, [{Condition, Run} | Done]).

arm(<<"empty">>) -> empty;
arm(<<"own">>) -> own;
arm(<<"other">>) -> other;
arm(<<"shuffled">>) -> shuffled;
arm(<<"places">>) -> places.

number(Text) -> binary_to_float(Text).
