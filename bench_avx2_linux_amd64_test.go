//go:build !benchcuda

package hellojensen

import (
	"errors"
	"simd/archsimd"
	"testing"
)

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

func requireAVX2(t testing.TB) {
	t.Helper()
	if !archsimd.X86.AVX2() {
		t.Skip("AVX2 unavailable on this CPU")
	}
}

func TestAddBoundaries(t *testing.T) {
	for _, cpu := range []struct {
		name string
		fill func(dst, a, b []uint32)
	}{{"Go", fillGo}, {"AVX2", fillAVX2}} {
		t.Run(cpu.name, func(t *testing.T) {
			if cpu.name == "AVX2" {
				requireAVX2(t)
			}
			checkBoundaries(t, func(a, b []uint32) ([]uint32, error) { return addHost(a, b, cpu.fill), nil })
		})
	}
}

func benchCPU(b *testing.B, fill func(dst, a, b []uint32)) {
	benchAdd(b, func(b *testing.B, resident bool, a, rhs []uint32) []uint32 {
		var dst []uint32
		if resident {
			dst = make([]uint32, len(a))
			for b.Loop() {
				fill(dst, a, rhs)
			}
		} else {
			for b.Loop() {
				dst = addHost(a, rhs, fill)
			}
		}
		return dst
	})
}

func BenchmarkAdd(b *testing.B) {
	requireAVX2(b)
	benchCPU(b, fillAVX2)
}

func BenchmarkAddGo(b *testing.B) { benchCPU(b, fillGo) }

func withAddTwice(n int, use func(run func(a, b, c []uint32) ([]uint32, error)) error) error {
	if !archsimd.X86.AVX2() {
		return errors.New("AVX2 unavailable on this CPU")
	}
	tmp := make([]uint32, n)
	return use(func(a, b, c []uint32) ([]uint32, error) {
		fillAVX2(tmp, a, b)
		out := make([]uint32, n)
		fillAVX2(out, tmp, c)
		return out, nil
	})
}
