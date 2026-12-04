package hellojensen

import (
	"fmt"
	"math/rand/v2"
	"testing"
)

// Small integer-valued FP32 inputs make every product and
// partial sum exact: the magnitude of a partial sum is at
// most 9*n. Use independent dense matrices so transposing
// or swapping operands changes the answer.
func matmulInputs(n int, seed uint64) ([]float32, []float32) {
	r := rand.New(rand.NewPCG(37, seed))
	a, b := make([]float32, n*n), make([]float32, n*n)
	for i := range a {
		a[i] = float32(r.IntN(7) - 3)
		b[i] = float32(r.IntN(7) - 3)
	}
	return a, b
}

func verifyMatmul(t testing.TB, n int, a, b, c []float32) {
	t.Helper()
	if len(c) != n*n {
		t.Fatalf("got %d elements, want %d", len(c), n*n)
	}
	for i := range n {
		for j := range n {
			var sum int64
			for k := range n {
				sum += int64(a[i*n+k]) * int64(b[k*n+j])
			}
			if c[i*n+j] != float32(sum) {
				t.Fatalf("C[%d,%d] = %g, want %d", i, j, c[i*n+j], sum)
			}
		}
	}
}

func TestMatmul(t *testing.T) {
	for _, n := range []int{1, 7, 16, 17, 31, 32, 63, 65, 129} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			err := withMatmul(n, func(run func([]float32, []float32) ([]float32, error)) error {
				a, b := matmulInputs(n, 1)
				first, err := run(a, b)
				if err != nil {
					return err
				}
				verifyMatmul(t, n, a, b, first)
				x, y := matmulInputs(n, 2)
				next, err := run(x, y)
				if err != nil {
					return err
				}
				verifyMatmul(t, n, x, y, next)
				verifyMatmul(t, n, a, b, first)
				return nil
			})
			if err != nil {
				t.Fatal(err)
			}
		})
	}
}

// Check C*r = A*(B*r) outside timing. This exercises the
// full-sized inputs in quadratic time; fixed projections aren't an
// exhaustive oracle.
func checkMatmulProjections(t testing.TB, n int, a, b, c []float32) {
	t.Helper()
	if len(c) != n*n {
		t.Fatalf("got %d elements, want %d", len(c), n*n)
	}
	rng := rand.New(rand.NewPCG(123, 456))
	r := make([]int64, n)
	br := make([]int64, n)
	for range 2 {
		for j := range r {
			r[j] = int64(rng.IntN(255) - 127)
		}
		for i := range n {
			var sum int64
			for j, x := range b[i*n : (i+1)*n] {
				sum += int64(x) * r[j]
			}
			br[i] = sum
		}
		for i := range n {
			var got, want int64
			for j, x := range c[i*n : (i+1)*n] {
				if !(x >= float32(-9*n) && x <= float32(9*n)) || float32(int64(x)) != x {
					t.Fatalf("invalid C[%d,%d] = %g", i, j, x)
				}
				got += int64(x) * r[j]
				want += int64(a[i*n+j]) * br[j]
			}
			if got != want {
				t.Fatalf("projection at row %d = %d, want %d", i, got, want)
			}
		}
	}
}

func BenchmarkMatmul(b *testing.B) {
	for _, n := range []int{32, 64, 128, 256, 512, 1024, 2048} {
		b.Run(fmt.Sprintf("HostSlices/n=%d", n), func(b *testing.B) {
			a, rhs := matmulInputs(n, 1)
			err := withMatmul(n, func(run func([]float32, []float32) ([]float32, error)) error {
				out, err := run(a, rhs)
				if err != nil {
					return err
				}
				checkMatmulProjections(b, n, a, rhs, out)
				for b.Loop() {
					out, err = run(a, rhs)
					if err != nil {
						return err
					}
				}
				checkMatmulProjections(b, n, a, rhs, out)
				// Conventional SGEMM count: one multiply and one add per FMA.
				b.ReportMetric(2*float64(n)*float64(n)*float64(n)*float64(b.N)/float64(b.Elapsed().Nanoseconds()), "GFLOP/s")
				return nil
			})
			if err != nil {
				b.Fatal(err)
			}
		})
	}
}
