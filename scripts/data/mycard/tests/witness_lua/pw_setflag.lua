-- ADR 0013 matched-EDOPro later-action fixture-support control: set the reader's flag directly,
-- with no public query. If the reader then activates, its script and activation path are
-- supported, so an empty list in the no-query arm is a real empty list, not a missing fixture.
PW_FLAG = 1
