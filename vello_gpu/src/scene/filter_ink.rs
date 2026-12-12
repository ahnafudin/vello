// Copyright 2026 the Vello Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Filter source bounds measured from the rasterized coverage of recorded paths.

use vello_common::geometry::RectU16;
use vello_common::strip::{Strip, visit_strip_fill_segments};
use vello_common::tile::Tile;

/// The tile-aligned bounds of covered pixels. The strip generator may include a tile of zero
/// alpha at a contour edge. Feeding that tile to the scheduler can change the decimation chain.
pub(super) fn bounds(strips: &[Strip], alphas: &[u8]) -> Option<RectU16> {
    const TEXELS_PER_TILE: usize = Tile::WIDTH as usize * Tile::HEIGHT as usize;
    let all = RectU16::new(
        0,
        0,
        u16::MAX.div_ceil(Tile::WIDTH),
        u16::MAX.div_ceil(Tile::HEIGHT),
    );
    let mut bounds = RectU16::INVERTED;
    visit_strip_fill_segments(
        strips,
        all,
        &mut bounds,
        |bounds, segment| {
            let start = segment.alpha_idx as usize;
            let count = usize::from(segment.tile_x1 - segment.tile_x0);
            let mut tiles =
                alphas[start..start + count * TEXELS_PER_TILE].chunks_exact(TEXELS_PER_TILE);
            let covered = |tile: &[u8]| tile.iter().any(|alpha| *alpha != 0);
            let Some(first) = tiles.clone().position(covered) else {
                return;
            };
            let last = tiles.rposition(covered).unwrap_or(first);
            let mut fill = segment.fill;
            // Both indices are within the original segment, whose coordinates fit in u16.
            fill.tile_x1 = fill.tile_x0 + u16::try_from(last + 1).unwrap();
            fill.tile_x0 += u16::try_from(first).unwrap();
            bounds.union(fill.pixel_rect());
        },
        |bounds, segment| bounds.union(segment.pixel_rect()),
    );
    (!bounds.is_empty()).then_some(bounds)
}

#[cfg(test)]
mod tests {
    use super::super::{RecordedDraw, Scene};
    use super::*;
    use vello_common::filter_effects::{Filter, FilterPrimitive};
    use vello_common::kurbo::{BezPath, Circle, Rect, RoundedRect, Shape};
    use vello_common::util::strip_bbox;

    /// Emit a zero-area contour whose edge the strip generator can still visit.
    fn add_empty_contour(path: &mut BezPath, x: f64) {
        path.move_to((x, 45.0));
        path.line_to((x, 51.0));
        path.close_path();
    }

    fn record(path: &BezPath, filtered: bool, nested: bool) -> (RectU16, Option<RectU16>) {
        let mut scene = Scene::new(257, 97);
        if filtered {
            scene.push_filter_layer(Filter::from_primitive(FilterPrimitive::GaussianBlurXY {
                std_deviation: [8.0, 0.0],
                linear_rgb: true,
            }));
        }
        if nested || !filtered {
            scene.push_opacity_layer(0.5);
        }
        scene.fill_path(path);
        if nested || !filtered {
            scene.pop_layer();
        }
        if filtered {
            scene.pop_layer();
        }
        let storage = scene.strip_storage.borrow();
        let reach = scene.recorder.draws.first().and_then(|draw| match draw {
            RecordedDraw::Path(path) => strip_bbox(&storage.strips[path.strips.clone()]),
            RecordedDraw::Rect(_) => None,
        });
        (scene.recorder.layers[0].bbox, reach)
    }

    #[test]
    fn filter_uses_the_same_region_for_non_rectangles_with_an_empty_edge_tile() {
        let shapes = [
            RoundedRect::from_rect(Rect::new(120.0, 44.0, 136.0, 52.0), 2.0).to_path(0.1),
            Circle::new((128.0, 48.0), 8.0).to_path(0.1),
        ];
        for shape in shapes {
            for nested in [false, true] {
                let (expected, raw) = record(&shape, true, nested);
                let raw = raw.expect("the base shape makes strips");
                assert!(!expected.is_empty(), "the base shape covers pixels");
                let mut one_tile_wider = false;
                for x in [136.0, 140.0] {
                    let mut variant = shape.clone();
                    add_empty_contour(&mut variant, x);
                    let (actual, reach) = record(&variant, true, nested);
                    let reach = reach.expect("the variant makes strips");
                    one_tile_wider |= reach.x1 == raw.x1 + Tile::WIDTH;
                    assert_eq!(
                        actual, expected,
                        "a zero-area contour moved the filter region at x={x}"
                    );
                }
                assert!(
                    one_tile_wider,
                    "at least one variant must add an empty edge tile"
                );
            }
        }
    }

    #[test]
    fn all_zero_coverage_is_empty_only_in_the_filter_source() {
        let mut shape = BezPath::new();
        add_empty_contour(&mut shape, 140.0);
        let (filtered, reach) = record(&shape, true, false);
        assert!(
            reach.is_some(),
            "the degenerate contour makes zero-alpha strips"
        );
        assert_eq!(
            filtered,
            RectU16::ZERO,
            "empty input needs no filter region"
        );
        let (plain, reach) = record(&shape, false, false);
        assert_eq!(Some(plain), reach, "regular layers keep their strip bounds");
    }

    #[test]
    fn source_bounds_include_solid_strip_gaps() {
        let strips = [
            Strip::new(4, 0, 0, false),
            Strip::new(20, 0, 16, true),
            Strip::sentinel(0, 32),
        ];
        assert_eq!(
            bounds(&strips, &[0; 32]),
            Some(RectU16::new(8, 0, 20, 4)),
            "solid fill between zero-alpha strips covers the gap"
        );
    }
}
