package hellojensen

import (
	"flag"
	"fmt"
	"math/rand/v2"
	"simd/archsimd"
	"testing"
)

// Use the same binary to refine a crossover interval after the first sweep.
var addSize = flag.Int("add-size", 0, "benchmark just this element count (0 runs the size sweep)")

func fillGo(dst, a, b []uint32) {
	for i := range dst {
		dst[i] = a[i] + b[i]
	}
}

func fillAVX2(dst, a, b []uint32) {
	i := 0
	for ; i+8 <= len(dst); i += 8 {
		x := archsimd.LoadUint32x8(a[i:])
		y := archsimd.LoadUint32x8(b[i:])
		x.Add(y).Store(dst[i:])
	}
	for ; i < len(dst); i++ {
		dst[i] = a[i] + b[i]
	}
}

func addHost(a, b []uint32, fill func(dst, a, b []uint32)) []uint32 {
	dst := make([]uint32, len(a))
	fill(dst, a, b)
	return dst
}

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

var cpuBackends = []struct {
	name string
	fill func(dst, a, b []uint32)
}{
	{"Go", fillGo},
	{"AVX2", fillAVX2},
}

func requireCPU(t testing.TB, name string) {
	t.Helper()
	if name == "AVX2" && !archsimd.X86.AVX2() {
		t.Skip("AVX2 unavailable on this CPU")
	}
}

func TestAddBoundaries(t *testing.T) {
	t.Logf("runtime AVX2 support: %t", archsimd.X86.AVX2())
	for _, n := range []int{7, 8, 9, 255, 256, 257} {
		a, b := inputs(n)
		for _, cpu := range cpuBackends {
			t.Run(fmt.Sprintf("n=%d/%s", n, cpu.name), func(t *testing.T) {
				requireCPU(t, cpu.name)
				dst := make([]uint32, n)
				cpu.fill(dst, a, b)
				verify(t, dst, a, b)
			})
		}
		t.Run(fmt.Sprintf("n=%d/CUDA", n), func(t *testing.T) {
			dst, err := Add(a, b)
			if err != nil {
				t.Fatal(err)
			}
			verify(t, dst, a, b)
		})
	}
}

func BenchmarkAdd(b *testing.B) {
	sizes := []int{8, 1025, 65536, 1048576, 16777216}
	if *addSize != 0 {
		if *addSize < 1 || *addSize >= 1<<32 {
			b.Fatal("-add-size must fit a positive uint32")
		}
		sizes = []int{*addSize}
	}
	for _, family := range []string{"HostSlices", "Resident"} {
		for _, n := range sizes {
			prefix := fmt.Sprintf("%s/n=%d/", family, n)
			for _, cpu := range cpuBackends {
				b.Run(prefix+cpu.name, func(b *testing.B) {
					requireCPU(b, cpu.name)
					a, rhs := inputs(n)
					b.SetBytes(12 * int64(n))
					var dst []uint32
					if family == "HostSlices" {
						for b.Loop() {
							dst = addHost(a, rhs, cpu.fill)
						}
					} else {
						dst = make([]uint32, n)
						for b.Loop() {
							cpu.fill(dst, a, rhs)
						}
					}
					verify(b, dst, a, rhs)
				})
			}
			b.Run(prefix+"CUDA", func(b *testing.B) {
				a, rhs := inputs(n)
				b.SetBytes(12 * int64(n)) // Logical traffic, independent of transfers or cache hits.
				var dst []uint32
				if family == "HostSlices" {
					for b.Loop() {
						var err error
						dst, err = Add(a, rhs)
						if err != nil {
							b.Fatal(err)
						}
					}
				} else {
					err := withResidentAdd(a, rhs, func(r *residentAdd) error {
						for b.Loop() {
							if err := r.launchSync(); err != nil {
								return err
							}
						}
						dst = make([]uint32, n)
						return r.read(dst)
					})
					if err != nil {
						b.Fatal(err)
					}
				}
				verify(b, dst, a, rhs)
			})
		}
	}
}
