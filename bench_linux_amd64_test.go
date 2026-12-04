package hellojensen

import (
	"flag"
	"fmt"
	"math/rand/v2"
	"testing"
)

// Refine a crossover interval without rebuilding either binary.
var addSize = flag.Int("add-size", 0, "benchmark just this element count (0 runs the size sweep)")

func inputs(n int) ([]uint32, []uint32) {
	rng := rand.New(rand.NewPCG(42, 0))
	a, b := make([]uint32, n), make([]uint32, n)
	for i := range a {
		a[i], b[i] = rng.Uint32(), rng.Uint32()
	}
	a[0], b[0] = 0xffffffff, 1
	return a, b
}

func verify(t testing.TB, dst, a, b []uint32) {
	t.Helper()
	if len(dst) != len(a) {
		t.Fatalf("got %d results, want %d", len(dst), len(a))
	}
	for i, x := range dst {
		if want := a[i] + b[i]; x != want {
			t.Fatalf("index %d: got %#x, want %#x", i, x, want)
		}
	}
}

func checkBoundaries(t *testing.T, add func(a, b []uint32) ([]uint32, error)) {
	t.Helper()
	for _, n := range []int{7, 8, 9, 255, 256, 257} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			a, rhs := inputs(n)
			dst, err := add(a, rhs)
			if err != nil {
				t.Fatal(err)
			}
			verify(t, dst, a, rhs)
		})
	}
}

func benchmarkSizes(b *testing.B) []int {
	b.Helper()
	if *addSize == 0 {
		return []int{8, 1025, 65536, 1048576, 16777216}
	}
	if *addSize < 1 || *addSize >= 1<<32 {
		b.Fatal("-add-size must fit a positive uint32")
	}
	return []int{*addSize}
}

func benchAdd(b *testing.B, run func(b *testing.B, resident bool, a, rhs []uint32) []uint32) {
	sizes := benchmarkSizes(b)
	for _, family := range []string{"HostSlices", "Resident"} {
		for _, n := range sizes {
			b.Run(fmt.Sprintf("%s/n=%d", family, n), func(b *testing.B) {
				a, rhs := inputs(n)
				b.SetBytes(12 * int64(n)) // Logical vector traffic, not hardware bandwidth.
				dst := run(b, family == "Resident", a, rhs)
				verify(b, dst, a, rhs)
			})
		}
	}
}
