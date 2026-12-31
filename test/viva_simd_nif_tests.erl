-module(viva_simd_nif_tests).
-include_lib("eunit/include/eunit.hrl").

numeric_inputs_test() ->
    case viva_simd_nif:is_simd_available() of
        true ->
            ?assertEqual(11.0, viva_simd_nif:simd_dot([1, 2], [3, 4])),
            ?assertEqual([4.0, 10.0, 18.0], viva_simd_nif:simd_mul([1, 2, 3], [4, 5, 6])),
            ?assertEqual([11.0], viva_simd_nif:simd_matmul([1, 2], [3, 4], 1, 2, 1)),
            ?assertEqual(6.0, viva_simd_nif:simd_sum([1, 2, 3])),
            ?assertEqual([2.0, 4.0], viva_simd_nif:simd_scale([1, 2], 2));
        false ->
            ?assertEqual(11.0, viva_simd_nif:simd_dot([1.0, 2.0], [3.0, 4.0])),
            ?assertEqual([4, 10, 18], viva_simd_nif:simd_mul([1, 2, 3], [4, 5, 6])),
            ?assertEqual([[11.0]], viva_simd_nif:simd_matmul([1, 2], [3, 4], 1, 2, 1)),
            ?assertEqual(6.0, viva_simd_nif:simd_sum([1, 2, 3])),
            ?assertEqual([2, 4], viva_simd_nif:simd_scale([1, 2], 2))
    end.

invalid_inputs_test() ->
    case viva_simd_nif:is_simd_available() of
        true ->
            ?assertError(badarg, viva_simd_nif:simd_dot([bad], [1.0])),
            ?assertError(badarg, viva_simd_nif:simd_matmul([1.0], [1.0], -1, -1, -1)),
            ?assertError(badarg, viva_simd_nif:simd_matmul([1.0], [1.0], 0, 1, 1)),
            ?assertError(badarg, viva_simd_nif:simd_matmul([bad], [1.0], 1, 1, 1));
        false ->
            ?assert(true)
    end.

availability_matches_library_presence_test() ->
    PrivDir = code:priv_dir(viva),
    LibraryExists = filelib:is_file(filename:join(PrivDir, "viva_simd_nif.so")),
    ?assertEqual(LibraryExists, viva_simd_nif:is_simd_available()).
