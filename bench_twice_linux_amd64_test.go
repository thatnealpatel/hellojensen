package hellojensen

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

func inputsTwice(n int) (a, b, c []uint32) {
	a, b = inputs(n)
	rng := rand.New(rand.NewPCG(42, 1))
	c = make([]uint32, n)
	for i := range c {
		c[i] = rng.Uint32()
	}
	// At index 0 the first addition wraps.
	// At the last index the second addition
	// wraps, including in the scalar tail or
	// partial CUDA block.
	a[n-1], b[n-1], c[n-1] = 0xfffffffe, 1, 2
	return a, b, c
}

func verifyTwice(t testing.TB, got, a, b, c []uint32) {
	t.Helper()
	if len(got) != len(a) {
		t.Fatalf("got %d results, want %d", len(got), len(a))
	}
	for i, x := range got {
		if want := (a[i] + b[i]) + c[i]; x != want {
			t.Fatalf("index %d: got %#x, want %#x", i, x, want)
		}
	}
}

func TestAddTwice(t *testing.T) {
	for _, n := range []int{7, 8, 9, 255, 256, 257, 1025} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			a, b, c := inputsTwice(n)
			err := withAddTwice(n, func(run func(a, b, c []uint32) ([]uint32, error)) error {
				first, err := run(a, b, c)
				if err != nil {
					return err
				}
				verifyTwice(t, first, a, b, c)
				// Reuse the workspace with changed
				// inputs. Detect stale uploads and
				// check that the caller still owns
				// the preceding result.
				x, y, z := inputsTwice(n)
				for i := range x {
					x[i]++
					y[i] += 2
					z[i] += 4
				}
				next, err := run(x, y, z)
				if err != nil {
					return err
				}
				verifyTwice(t, next, x, y, z)
				verifyTwice(t, first, a, b, c)
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

func BenchmarkAddTwice(b *testing.B) {
	for _, n := range benchmarkSizes(b) {
		b.Run(fmt.Sprintf("HostSlices/n=%d", n), func(b *testing.B) {
			a, rhs, c := inputsTwice(n)
			b.SetBytes(24 * int64(n)) // Two logical vector adds; not PCIe or DRAM traffic.
			err := withAddTwice(n, func(run func(a, b, c []uint32) ([]uint32, error)) error {
				// Exercise both passes before timing
				// (including any lazy driver work).
				out, err := run(a, rhs, c)
				if err != nil {
					return err
				}
				verifyTwice(b, out, a, rhs, c)
				for b.Loop() {
					out, err = run(a, rhs, c)
					if err != nil {
						return err
					}
				}
				verifyTwice(b, out, a, rhs, c)
				return nil
			})
			if err != nil {
				b.Fatal(err)
			}
		})
	}
}
