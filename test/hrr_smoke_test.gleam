import viva/memory/hrr

/// An empty dimension must not create a descending range of samples.
pub fn empty_hrr_shape_test() {
  assert hrr.random(0) == hrr.from_list([])
  assert hrr.random(-1) == hrr.from_list([])
  let assert [_] = hrr.to_list(hrr.random(1))
  assert hrr.seeded(0, 1) == hrr.from_list([])
  assert hrr.seeded(-1, 1) == hrr.from_list([])
}

/// A seed gives one vector, of about unit length as in `random`.
pub fn seeded_vector_test() {
  let a = hrr.seeded(512, 7)
  assert a == hrr.seeded(512, 7)
  assert a != hrr.seeded(512, 8)
  let length = hrr.dot(a, a)
  assert length >. 0.8 && length <. 1.2
}

/// A malformed sequence must not silently omit items and shift later positions.
pub fn mixed_dimensions_rejected_test() {
  let base = hrr.from_list([1.0, 0.0])
  let bad = hrr.zeros(3)
  let expected = Error(hrr.DimensionMismatch(2, 3))
  assert hrr.superpose([base, bad]) == expected
  assert hrr.encode_sequence([base, bad, base], base) == expected
  assert hrr.encode_sequence([bad], base) == expected
  let assert Ok(sum) = hrr.encode_sequence([base, base], base)
  assert hrr.to_list(sum) == [2.0, 0.0]
}

pub fn bind_unbind_roundtrip_test() {
  let a = hrr.random(512)
  let b = hrr.random(512)
  let assert Ok(trace) = hrr.bind(a, b)
  let assert Ok(recovered) = hrr.unbind(trace, a)
  assert hrr.similarity(recovered, b) >. 0.5
}

pub fn similarity_self_test() {
  let a = hrr.random(128)
  assert hrr.similarity(a, a) >. 0.99
}

pub fn from_list_roundtrip_test() {
  let h = hrr.from_list([1.0, 0.0, 0.0, 0.0])
  assert hrr.dim(h) == 4
  assert hrr.to_list(h) == [1.0, 0.0, 0.0, 0.0]
}
