import numpy as np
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
