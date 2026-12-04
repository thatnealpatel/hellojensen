//go:build benchcuda

package hellojensen

import "testing"

func TestAddBoundaries(t *testing.T) { checkBoundaries(t, Add) }

func BenchmarkAdd(b *testing.B) {
	benchAdd(b, func(b *testing.B, resident bool, a, rhs []uint32) []uint32 {
		var dst []uint32
		if resident {
			err := withResidentAdd(a, rhs, func(r *residentAdd) error {
				for b.Loop() {
					if err := r.launchSync(); err != nil {
						return err
					}
				}
				dst = make([]uint32, len(a))
				return r.read(dst)
			})
			if err != nil {
				b.Fatal(err)
			}
		} else {
			for b.Loop() {
				var err error
				dst, err = Add(a, rhs)
				if err != nil {
					b.Fatal(err)
				}
			}
		}
		return dst
	})
}
