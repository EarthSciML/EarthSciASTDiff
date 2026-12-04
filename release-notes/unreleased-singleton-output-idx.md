- A `faq` whose `output_idx` holds the singleton literal `1` (esm-spec
  §4.3.1) is differentiated in every binding instead of refused with
  "singleton `1` output_idx entries not supported yet": its bands are those
  of its named output indices, pinned to row 1 on each singleton dimension.
  EarthSciDiscretizations' tracer flux-boundary rule writes the two boundary
  layers of vertical mixing this way, so a column chemistry model that mixes
  its gases vertically (EqWeFiC's CBMZColumn) can be differentiated. An
  operator definition or observed whose body is such a `faq` has extent 1 on
  each singleton dimension; any other literal entry is refused. Fixture:
  `singleton_output_idx.esm`.
