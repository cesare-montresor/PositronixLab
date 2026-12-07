import pytest
import torch

from positronixlab.modularspace import ClusterIdentityTracker, match_clusters, overlap_matrix


def _t(values):
    return torch.tensor(values, dtype=torch.long)


def test_overlap_matrix_ignores_noise_and_sorts_ids():
    old = _t([0, 0, 1, 1, -1])
    new = _t([5, 5, 2, -1, 2])
    overlap, new_ids, old_ids = overlap_matrix(old, new)
    assert new_ids.tolist() == [2, 5]
    assert old_ids.tolist() == [0, 1]
    assert overlap.tolist() == [[0.0, 1.0], [2.0, 0.0]]


def test_relabelled_clusters_survive():
    m = match_clusters(_t([0, 0, 0, 1, 1, 1]), _t([1, 1, 1, 0, 0, 0]))
    assert m.kind == ("survive", "survive")
    assert m.inherits == (1, 0)
    assert m.ended == ()


def test_one_unit_moving_keeps_both_identities():
    m = match_clusters(_t([0, 0, 0, 0, 1, 1, 1, 1]), _t([0, 0, 0, 1, 1, 1, 1, 1]))
    assert m.kind == ("survive", "survive")
    assert m.inherits == (0, 1)


def test_split_off_piece_is_a_new_lineage_from_its_parent():
    # Old cluster 0 (6 units) keeps 4 units in new 0; 2 units leave as new 1.
    m = match_clusters(_t([0, 0, 0, 0, 0, 0, 1, 1]), _t([0, 0, 0, 0, 1, 1, 2, 2]))
    assert m.kind == ("survive", "split", "survive")
    assert m.inherits == (0, -1, 1)
    assert m.sources[1] == ((0, 1.0),)


def test_even_split_keeps_identity_in_one_fragment():
    # No fragment holds more than half: the largest (tie -> lowest id) carries the identity.
    m = match_clusters(_t([0, 0, 0, 0]), _t([0, 0, 1, 1]))
    assert m.kind == ("survive", "split")
    assert m.inherits == (0, -1)
    assert m.ended == ()


def test_merge_carries_parent_lineage_and_size_weights():
    # Old 0 (4 units) and old 1 (2 units) become one cluster: most of it comes from old 0.
    m = match_clusters(_t([0, 0, 0, 0, 1, 1]), _t([0, 0, 0, 0, 0, 0]))
    assert m.kind == ("merge",)
    assert m.inherits == (0,)
    assert m.sources[0] == ((0, 4.0), (1, 2.0))
    assert m.ended == (1,)


def test_cluster_of_minorities_is_new_with_overlap_sources():
    old = _t([0, 0, 0, 1, 1, 1, 2, 2, 2])
    new = _t([0, 0, 3, 1, 1, 3, 2, 2, 3])  # new 3 takes one unit from each old cluster
    m = match_clusters(old, new)
    assert m.kind == ("survive", "survive", "survive", "new")
    assert m.sources[3] == ((0, 1.0), (1, 1.0), (2, 1.0))


def test_cluster_dissolving_into_noise_ends():
    m = match_clusters(_t([0, 0, 1, 1]), _t([0, 0, -1, -1]))
    assert m.kind == ("survive",)
    assert m.ended == (1,)


def test_fraction_must_keep_majorities_unique():
    with pytest.raises(ValueError):
        match_clusters(_t([0, 1]), _t([0, 1]), fraction=0.4)
    with pytest.raises(ValueError):
        ClusterIdentityTracker(fraction=1.0)


def test_tracker_lineages_follow_identity_and_are_never_reused():
    tracker = ClusterIdentityTracker()
    t0 = tracker.step(_t([0, 0, 0, 0, 1, 1]))
    assert t0.kind == ("new", "new") and t0.lineage.tolist() == [0, 1]

    t1 = tracker.step(_t([1, 1, 1, 1, 0, 0]))  # relabel
    assert t1.lineage.tolist() == [1, 0]
    assert t1.lineage_of(1) == 0

    t2 = tracker.step(_t([1, 1, 1, 2, 0, 0]))  # one unit leaves lineage 0 on its own
    assert t2.kind == ("survive", "survive", "split")
    assert t2.lineage.tolist() == [1, 0, 2]
    assert t2.sources[2] == ((0, 1.0),)

    t3 = tracker.step(_t([0, 0, 0, 0, 0, 0]))  # everything merges into lineage 0
    assert t3.kind == ("merge",)
    assert t3.lineage.tolist() == [0]
    assert set(t3.ended) == {1, 2}

    t4 = tracker.step(_t([0, 0, 0, 1, 1, 1]))
    assert t4.lineage.tolist() == [0, 3]  # fresh id, 1 and 2 are not reused
