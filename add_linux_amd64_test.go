package hellojensen

import "testing"

func TestHostOnlyInputs(t *testing.T) {
	if out, err := Add(nil, []uint32{}); err != nil || out == nil || len(out) != 0 {
		t.Fatalf("Add(empty, empty) = %v, %v", out, err)
	}
	if _, err := Add(nil, []uint32{1}); err == nil {
		t.Fatal("accepted unequal lengths")
	}
}

func TestBlockCount(t *testing.T) {
	for _, tc := range []struct {
		n      uint64
		blocks uint32
	}{
		{0, 0}, {255, 1}, {256, 1}, {257, 2}, {1025, 5}, {1<<32 - 1, 1 << 24},
	} {
		if got, err := blockCount(tc.n); err != nil || got != tc.blocks {
			t.Errorf("blockCount(%d) = %d, %v; want %d", tc.n, got, err, tc.blocks)
		}
	}
	if _, err := blockCount(1 << 32); err == nil {
		t.Error("accepted 2^32 elements")
	}
}
