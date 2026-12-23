import os

import numpy as np
import pytest
import zarr

from align_toolbox.foundation import image_io


def _write_point_store(path, frames, time_unit="minute", acquisition_date=None):
    # A store laid out like the tiffseries2zarr converter writes it: (t, c, y, x),
    # one chunk per plane, all time points in one shard.
    root = zarr.open_group(str(path), mode="w")
    array = root.create_array(
        "s0",
        shape=frames.shape,
        chunks=(1, 1, *frames.shape[-2:]),
        shards=frames.shape,
        dtype=frames.dtype,
        dimension_names=["t", "c", "y", "x"],
    )
    array[:] = frames
    root.attrs["ome"] = {
        "version": "0.5",
        "multiscales": [
            {
                "axes": [
                    {"name": "t", "type": "time", "unit": time_unit},
                    {"name": "c", "type": "channel"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"},
                ],
                "datasets": [
                    {
                        "path": "s0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [10.0, 1.0, 0.65, 0.65]}
                        ],
                    }
                ],
            }
        ],
    }
    if acquisition_date is not None:
        root.attrs["acquisition_date"] = acquisition_date


def _worm_frames(n_t, blob_widths=None):
    # (T, 3, 128, 128) frames with a bright rectangle in channel 0 that grows in time.
    frames = np.zeros((n_t, 3, 128, 128), dtype=np.uint16)
    for t in range(n_t):
        width = blob_widths[t] if blob_widths else 50 + 5 * t
        frames[t, 0, 30:100, 20 : 20 + width] = 4000
        frames[t, 1] = 7
    return frames


def test_image_io_reads_converter_layout(tmp_path):

    _write_point_store(
        tmp_path / "exp_Point0.zarr",
        _worm_frames(3),
        acquisition_date="2026-01-01T10:00:00",
    )
    _write_point_store(tmp_path / "exp_Point2.zarr", _worm_frames(2))

    filemap = image_io.get_dir_filemap(str(tmp_path), only_written=False)
    assert filemap.select("Point", "Time").rows() == [
        (0, 0),
        (0, 1),
        (0, 2),
        (2, 0),
        (2, 1),
        (2, 2),
    ]
    # Point 2 has no third time point: filled as a missing image.
    assert filemap["ImagePath"][-1] is None

    ref = filemap["ImagePath"][1]
    assert image_io.get_time_point(ref) == (1, 0)
    # Same layout as read_tiff_file on a CYX TIFF, channel selection included.
    assert image_io.read_image(ref).shape == (3, 128, 128)
    assert image_io.read_image(ref, channels_to_keep=[1]).shape == (128, 128)
    assert image_io.read_image(ref, channels_to_keep=[1]).max() == 7
    assert image_io.check_if_stack(ref) == (False, (1, 1))
    # Time points are 10 minutes apart from the store's acquisition date.
    assert image_io.get_acquisition_date(ref).isoformat() == "2026-01-01T10:10:00"


def test_image_io_output_stores_track_written_time_points(tmp_path):

    _write_point_store(tmp_path / "raw" / "exp_Point0.zarr", _worm_frames(3))
    inputs = image_io.get_dir_filemap(str(tmp_path / "raw"))["ImagePath"].to_list()
    outputs = [image_io.output_ref(ref, str(tmp_path / "seg")) for ref in inputs]
    assert outputs[1] == image_io.make_ref(tmp_path / "seg" / "exp_Point0.zarr", 1)

    image_io.create_output_stores(inputs, outputs, (128, 128), np.uint8, "yx")
    assert not image_io.exists(outputs[1])
    # An empty mask is still a written time point.
    image_io.write_image(outputs[1], np.zeros((128, 128), dtype=np.uint8))
    assert image_io.exists(outputs[1]) and not image_io.exists(outputs[0])
    assert image_io.get_dir_filemap(str(tmp_path / "seg"))["ImagePath"].to_list() == [
        None,
        outputs[1],
        None,
    ]


def test_image_io_padded_store_restores_frame_shape(tmp_path):

    _write_point_store(tmp_path / "raw" / "exp_Point0.zarr", _worm_frames(2))
    inputs = image_io.get_dir_filemap(str(tmp_path / "raw"))["ImagePath"].to_list()
    outputs = [image_io.output_ref(ref, str(tmp_path / "str")) for ref in inputs]
    image_io.create_output_stores(
        inputs, outputs, (2, 40, 200), np.uint16, "cyx", padded=True
    )

    small = np.arange(2 * 20 * 90, dtype=np.uint16).reshape(2, 20, 90)
    image_io.write_image(outputs[0], small)
    image_io.write_image(outputs[1], np.ones((2, 30, 150), dtype=np.uint16))
    assert np.array_equal(image_io.read_image(outputs[0]), small)
    assert image_io.read_image(outputs[1], channels_to_keep=[1]).shape == (30, 150)




def test_image_io_signature_changes_when_time_point_is_rewritten(tmp_path):
    _write_point_store(tmp_path / "raw" / "exp_Point0.zarr", _worm_frames(2))
    inputs = image_io.get_dir_filemap(str(tmp_path / "raw"))["ImagePath"].to_list()
    outputs = [image_io.output_ref(ref, str(tmp_path / "seg")) for ref in inputs]
    image_io.create_output_stores(inputs, outputs, (128, 128), np.uint8, "yx")
    image_io.write_image(outputs[0], np.zeros((128, 128), dtype=np.uint8))
    image_io.write_image(outputs[1], np.zeros((128, 128), dtype=np.uint8))
    before = [image_io.signature(ref) for ref in outputs]

    # content that compresses to another size: robust to coarse file timestamps
    noise = (np.arange(128 * 128) * 7919 % 251).astype(np.uint8).reshape(128, 128)
    image_io.write_image(outputs[1], noise)
    assert image_io.signature(outputs[0]) == before[0]
    assert image_io.signature(outputs[1]) != before[1]


def _sharded_outputs(tmp_path, n_t, shard_size, padded=False, frame_shape=(128, 128)):
    # Raw store with n_t time points and its pre-created sharded output store.
    _write_point_store(tmp_path / "raw" / "exp_Point0.zarr", _worm_frames(n_t))
    inputs = image_io.get_dir_filemap(str(tmp_path / "raw"))["ImagePath"].to_list()
    outputs = [image_io.output_ref(ref, str(tmp_path / "out")) for ref in inputs]
    image_io.create_output_stores(
        inputs, outputs, frame_shape, np.uint16, "yx", padded=padded,
        shard_size=shard_size,
    )
    return outputs


def _files(store):
    return sorted(
        os.path.relpath(os.path.join(root, name), store)
        for root, _, names in os.walk(store)
        for name in names
    )


def test_image_io_group_by_shard(tmp_path):
    outputs = _sharded_outputs(tmp_path, 5, 2)
    assert image_io.shard_size(image_io.parse_ref(outputs[0])[0]) == 2
    assert image_io.group_by_shard(outputs) == [[0, 1], [2, 3], [4]]
    # TIFF paths are one group each
    assert image_io.group_by_shard(["a.tiff", "b.tiff"]) == [[0], [1]]


def test_image_io_write_shard_writes_one_file_per_shard(tmp_path):
    outputs = _sharded_outputs(tmp_path, 5, 2)
    frames = [np.full((128, 128), t + 1, dtype=np.uint16) for t in range(5)]
    for group in image_io.group_by_shard(outputs):
        image_io.write_shard([outputs[i] for i in group], [frames[i] for i in group])

    store = image_io.parse_ref(outputs[0])[0]
    # one file per shard (3), plus the two metadata files
    assert _files(store) == sorted(
        [os.path.join("s0", "c", str(i), "0", "0") for i in range(3)]
        + [os.path.join("s0", "zarr.json"), "zarr.json"]
    )
    for ref, frame in zip(outputs, frames):
        assert image_io.exists(ref)
        assert np.array_equal(image_io.read_image(ref), frame)


def test_image_io_write_shard_padded_and_missing_time_points(tmp_path):
    outputs = _sharded_outputs(tmp_path, 3, 3, padded=True, frame_shape=(40, 200))
    small, empty = np.ones((30, 150), dtype=np.uint16), np.zeros((5, 5), np.uint16)
    # t=1 missing (no input, or failed): not handed to the writer
    image_io.write_shard([outputs[0], outputs[2]], [small, empty])

    assert np.array_equal(image_io.read_image(outputs[0]), small)
    assert image_io.read_image(outputs[2]).shape == (5, 5)
    # an empty image is written, a missing one stays missing
    assert image_io.exists(outputs[2]) and not image_io.exists(outputs[1])
    store_dir = str(tmp_path / "out")
    assert image_io.get_dir_filemap(store_dir)["ImagePath"].to_list() == [
        outputs[0], None, outputs[2]
    ]
    # real sizes live in the store's attributes, not in an extra array
    store = image_io.parse_ref(outputs[0])[0]
    shard = os.path.join("s0", "c", "0", "0", "0")
    assert _files(store) == sorted([shard, os.path.join("s0", "zarr.json"), "zarr.json"])


def test_image_io_existing_store_without_record_is_rejected(tmp_path):
    outputs = _sharded_outputs(tmp_path, 2, 2)
    store = image_io.parse_ref(outputs[0])[0]
    del zarr.open_group(store, mode="r+").attrs[image_io.RECORD_ATTR]
    with pytest.raises(ValueError, match="Delete it"):
        image_io.create_output_stores(
            image_io.get_dir_filemap(str(tmp_path / "raw"))["ImagePath"].to_list(),
            outputs, (128, 128), np.uint16, "yx", shard_size=2,
        )


def test_image_io_write_shard_rejects_refs_of_several_shards(tmp_path):
    outputs = _sharded_outputs(tmp_path, 4, 2)
    image = np.zeros((128, 128), dtype=np.uint16)
    with pytest.raises(ValueError):
        image_io.write_shard([outputs[1], outputs[2]], [image, image])


def test_image_io_existing_store_with_other_shard_size_is_rejected(tmp_path):
    _sharded_outputs(tmp_path, 4, 2)
    with pytest.raises(ValueError):
        image_io.create_output_stores(
            image_io.get_dir_filemap(str(tmp_path / "raw"))["ImagePath"].to_list(),
            [image_io.make_ref(tmp_path / "out" / "exp_Point0.zarr", t) for t in range(4)],
            (128, 128), np.uint16, "yx", shard_size=4,
        )


def test_image_io_write_shard_keeps_time_points_missing_on_rewrite(tmp_path):
    outputs = _sharded_outputs(tmp_path, 3, 3, padded=True, frame_shape=(40, 200))
    old = [np.full((30, 100 + t), t + 1, dtype=np.uint16) for t in range(3)]
    image_io.write_shard(outputs, old)

    # rerun that skips t=1 (e.g. an Ignore frame): t=1 keeps its old frame
    new = np.full((20, 50), 9, dtype=np.uint16)
    image_io.write_shard([outputs[0], outputs[2]], [new, new])
    assert np.array_equal(image_io.read_image(outputs[0]), new)
    assert np.array_equal(image_io.read_image(outputs[1]), old[1])
    assert np.array_equal(image_io.read_image(outputs[2]), new)
    assert all(image_io.exists(ref) for ref in outputs)
