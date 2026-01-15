"""Main module for camsort package."""

##### IMPORTS #####

import abc
import collections
import dataclasses
import datetime
import fractions
import functools
import itertools
import json
import logging
import logging.config
import os
import pathlib
import warnings
from collections.abc import Collection, Mapping
from typing import Any, Literal, NamedTuple

import contextily as cx
import geopy.distance
import numpy as np
import pandas as pd
import requests
from matplotlib import axes, dates
from matplotlib import pyplot as plt
from mpl_toolkits import mplot3d
from PIL import ExifTags, Image
from sklearn import cluster

##### CONSTANTS #####

LOG = logging.getLogger(__name__)

_IMAGE_SUFFIXES = {".jpg", ".png"}
_VIDEO_SUFFIXES = {".mp4", ".mp"}


##### CLASSES & FUNCTIONS #####

_BasicScalars = int | float | str
_Serializable = (
    _BasicScalars | Collection[_BasicScalars] | Mapping[_BasicScalars, _BasicScalars]
)


def degrees_minutes_to_decimal(
    latitude: tuple[float, float, float],
    longitude: tuple[float, float, float],
    latitude_ref: Literal["N", "S"],
    longitude_ref: Literal["E", "W"],
) -> tuple[float, float]:
    """Convert latitude / longitude from minutes and seconds to decimal degrees."""
    lat = latitude[0] + (latitude[1] / 60) + (latitude[2] / 3600)
    lon = longitude[0] + (longitude[1] / 60) + (longitude[2] / 3600)
    if latitude_ref == "S":
        lat *= -1
    if longitude_ref == "W":
        lon *= -1

    return float(lat), float(lon)


class Location(NamedTuple):
    """Image location coordinates and altitude."""

    longitude: float
    latitude: float
    altitude: float


def _basic_types(value: Any) -> _Serializable:
    if isinstance(value, (int, float, str)):
        return value
    if isinstance(value, Mapping):
        return type(value)({i: _basic_types(j) for i, j in value.items()})
    if isinstance(value, Collection):
        return type(value)(_basic_types(i) for i in value)
    if isinstance(value, (datetime.date, datetime.datetime)):
        return value.isoformat()

    try:
        int(value)
    except ValueError:
        return str(value)

    return int(value) if int(value) == float(value) else float(value)


class JSONSerializable(abc.ABC):
    """Class containing a method for serializing to valid JSON types."""

    @abc.abstractmethod
    def __json__(self) -> _Serializable:
        """Serialize class to acceptable JSON types."""
        raise NotImplementedError("Abstract method")


@dataclasses.dataclass
class MediaFile(JSONSerializable):
    """Metadata for media files."""

    path: pathlib.Path
    extras: list[str] | None = None

    _metadata: str | None = None

    def __post_init__(self) -> None:
        """Find JSON metadata in extras."""
        if self.extras is None:
            return

        json_files = [i for i in self.extras if i.endswith(".json")]
        if len(json_files) > 0:
            self._metadata = json_files[0]
            if len(json_files) > 1:
                warnings.warn(
                    f"found {len(json_files)} JSON metadata? files for {self.path.name}",
                    RuntimeWarning,
                    stacklevel=2,
                )

    def __json__(self) -> _Serializable:
        """Serialize class to acceptable JSON types."""
        data = dataclasses.asdict(self)
        if self._metadata is not None:
            data["metadata"] = self.load_metadata()
        data["dates"] = self.dates()
        return data

    @property
    def paths(self) -> list[pathlib.Path]:
        """Paths to media file and any supplementary files."""
        paths = [self.path]
        if self.extras is not None:
            paths.extend(self.path.with_name(i) for i in self.extras)

        return paths

    def load_metadata(self) -> dict:
        """Load supplementary metadata file."""
        if self._metadata is None:
            raise ValueError("no supplementary file")
        path = self.path.with_name(self._metadata)
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)

    @functools.cached_property
    def filestats(self) -> os.stat_result:
        """OS file stats for the media path."""
        return self.path.stat()

    @property
    def created_at(self) -> datetime.datetime:
        """Created date / time for the media file."""
        return datetime.datetime.fromtimestamp(self.filestats.st_birthtime)

    def dates(self) -> dict[str, datetime.datetime]:
        """Get created and modified dates from file stats."""
        return {
            "created": self.created_at,
            "modified": datetime.datetime.fromtimestamp(self.filestats.st_mtime),
        }


class ImageFile(MediaFile):
    """Metadata for image file."""

    def __json__(self) -> dict:
        """Serialize class to acceptable JSON types."""
        data = super().__json__()

        tags = self.load_tags()
        # Attempt to convert tags to JSON serializable types
        data["exif"] = {ExifTags.TAGS[i]: _basic_types(j) for i, j in tags.items()}
        data["location"] = self.location._asdict()
        return data

    def load_tags(self) -> dict[int, _Serializable]:
        """Load exif tags for image."""
        with Image.open(self.path) as image:
            exif = image.getexif()
            tags = dict(exif.items())
            tags[ExifTags.Base.GPSInfo] = {
                ExifTags.GPSTAGS[i]: j for i, j in exif.get_ifd(ExifTags.Base.GPSInfo).items()
            }

        return tags

    @property
    def created_at(self) -> datetime.datetime:
        """Created date / time for the media file."""
        tags = self.load_tags()
        try:
            return datetime.datetime.strptime(
                tags[ExifTags.Base.DateTime], "%Y:%m:%d %H:%M:%S"
            )
        except KeyError:
            return datetime.datetime.fromtimestamp(self.filestats.st_mtime)

    @functools.cached_property
    def location(self) -> Location:
        """Image location as longitude, latitude and altitude."""
        gps = self.load_tags()[ExifTags.Base.GPSInfo]

        lat = ExifTags.GPSTAGS[ExifTags.GPS.GPSLatitude]
        lon = ExifTags.GPSTAGS[ExifTags.GPS.GPSLongitude]
        lat_ref = ExifTags.GPSTAGS[ExifTags.GPS.GPSLatitudeRef]
        lon_ref = ExifTags.GPSTAGS[ExifTags.GPS.GPSLongitudeRef]

        try:
            latitude, longitude = degrees_minutes_to_decimal(
                gps[lat], gps[lon], gps[lat_ref], gps[lon_ref]
            )
        except KeyError:
            latitude, longitude = np.nan, np.nan

        return Location(longitude, latitude, gps.get(ExifTags.GPS.GPSAltitude, np.nan))


@dataclasses.dataclass
class LegendMeta:
    """Details for adding a legend to a plot."""

    column: str
    title: str | None = None

    @property
    def full_title(self) -> str:
        """Title, or column name if title not given."""
        if self.title is None:
            return self.column
        return self.title


def _json_encoder(
    obj: JSONSerializable | pathlib.Path | datetime.datetime | datetime.date,
) -> _Serializable:
    if hasattr(obj, "__json__"):
        return obj.__json__()
    if isinstance(obj, pathlib.Path):
        return str(obj.resolve())
    if isinstance(obj, (datetime.datetime, datetime.date)):
        return obj.isoformat()
    if isinstance(obj, bytes):
        return obj.decode()
    if isinstance(obj, fractions.Fraction):
        return str(obj)
    raise TypeError(f"{type(obj)} not JSON serializable")


def dump_json(path: pathlib.Path, obj: object) -> None:
    """Dump `obj` to JSON file."""
    LOG.info("Writing JSON")
    with path.open("w", encoding="utf-8") as file:
        json.dump(obj, file, indent=4, default=_json_encoder)
    LOG.info("Written: %s", path)


def find_media_files(base_folder: pathlib.Path) -> dict[str, list[MediaFile]]:
    """Find images and videos in `base_folder` and sub-folders."""
    LOG.info("Finding media within %s", base_folder)
    media_files: dict[str, list[MediaFile]] = collections.defaultdict(list)

    count = 0
    count_other = 0
    for folder, _, filenames in base_folder.walk():
        for name in filenames:
            path = folder / name
            if path.suffix.lower() in _IMAGE_SUFFIXES:
                media_class = ImageFile
            elif path.suffix.lower() in _VIDEO_SUFFIXES:
                media_class = MediaFile
            else:
                count_other += 1
                continue

            extras = [i for i in filenames if i.startswith(name) and i != name]
            if len(extras) == 0:
                media = media_class(path)
            else:
                media = media_class(path, extras=extras)

            media_files[name].append(media)
            count += 1

    LOG.info(
        "Finished searching: %s media files found and %s others",
        f"{count:,}",
        f"{count_other:,}",
    )
    return dict(media_files)


def group_images(images: list[ImageFile], output_path: pathlib.Path) -> None:
    """Cluster images into groups."""
    data = pd.DataFrame(
        [
            (
                i.path.resolve(),
                i.path.stem,
                i.location.latitude,
                i.location.longitude,
                i.created_at,
            )
            for i in images
        ],
        columns=["path", "name", "latitude", "longitude", "datetime"],
    )
    # Aggregate timestamp to day only, as we don't need anymore precision than that
    data["timestamp"] = dates.date2num(data["datetime"].dt.date)

    location_mask = ~data[["latitude", "longitude"]].isna().any(axis=1)
    date_mask = ~data["timestamp"].isna()

    LOG.info(
        "%s (%s) have location, %s (%s) have a timestamp and %s (%s) have both",
        f"{location_mask.sum():,}",
        f"{location_mask.sum() / len(data):.1%}",
        f"{date_mask.sum():,}",
        f"{date_mask.sum() / len(data):.1%}",
        f"{(location_mask & date_mask).sum():,}",
        f"{(location_mask & date_mask).sum() / len(data):.1%}",
    )

    rng = np.random.default_rng()
    data["group"] = rng.integers(0, 10, len(data))
    _plot_full_and_separate(output_path, data, location_mask, date_mask, "Random Clusters")

    cluster_data = data[["longitude", "latitude", "timestamp"]].fillna(
        data[["longitude", "latitude", "timestamp"]].mean()
    )
    cluster_data = (cluster_data - cluster_data.min()) / (
        cluster_data.max() - cluster_data.min()
    )

    for n_clusters in (50, 100):
        LOG.info("Fitting KMeans clustering for %s clusters", n_clusters)
        # KMeans doesn't allow Nans, fill with mean to have least impact on clustering
        kmeans = cluster.KMeans(n_clusters).fit(cluster_data)
        data["group"] = kmeans.predict(cluster_data)
        _plot_full_and_separate(
            output_path,
            data,
            location_mask,
            date_mask,
            f"KMeans {n_clusters} Clusters",
            metadata={"KMeans Inertia": _fmt_number(kmeans.inertia_)},
        )

    for threshhold in (0.01, 0.05, 0.1):
        LOG.info("Fitting Agglomerative clustering with %s threshold")
        agglom = cluster.AgglomerativeClustering(
            n_clusters=None, distance_threshold=threshhold
        )
        data["group"] = agglom.fit_predict(cluster_data)
        _plot_full_and_separate(
            output_path,
            data,
            location_mask,
            date_mask,
            f"Agglomerative Clusters - {threshhold}",
        )


def _distance(x: pd.Series, centroid: tuple[float, float]) -> float:
    if x.isna().any():
        return np.nan
    return geopy.distance.distance((x["latitude"], x["longitude"]), centroid).km


def _plot_full_and_separate(
    output_path: pathlib.Path,
    data: pd.DataFrame,
    location_mask: pd.Series,
    date_mask: pd.Series,
    cluster_title: str,
    metadata: dict[str, str | int | float | bool] | None = None,
) -> None:
    output_path = output_path.parent / cluster_title / output_path.name
    output_path.parent.mkdir(exist_ok=True)

    def func(x: pd.DataFrame) -> pd.Series:
        if x.isna().all().all():
            return pd.Series([np.nan] * len(x), index=x.index)

        centroid = (x["latitude"].median(), x["longitude"].median())
        return x.apply(_distance, axis=1, centroid=centroid)

    data["centroid_distance"] = data.groupby("group", as_index=False, group_keys=False)[
        ["latitude", "longitude"]
    ].apply(func)

    csv_path = output_path.with_suffix(".csv")
    data.to_csv(csv_path, index=False)
    LOG.info("Written: %s", csv_path)

    LOG.debug("Plotting all random groups")
    plot_locations_timeline(
        output_path,
        data,
        location_mask,
        date_mask,
        legend=LegendMeta("group", "Random Clusters"),
        fig_title=f"All Images from {cluster_title}",
        metadata=metadata,
    )

    for name, group in data.groupby("group"):
        LOG.debug("Plotting group %s", name)
        plot_locations_timeline(
            output_path.with_name(output_path.stem + f"-{name}{output_path.suffix}"),
            group,
            location_mask[group.index],
            date_mask[group.index],
            fig_title=f"Group {name} from {cluster_title}",
            metadata=metadata,
        )


def _fmt_number(value: int | float) -> str:
    if isinstance(value, int):
        return f"{value:,}"
    if value < 0.01 or value > 1e10:
        return f"{value:.1e}"
    return f"{value:,.1f}"


def plot_locations_timeline(
    output_path: pathlib.Path,
    data: pd.DataFrame,
    location_mask: pd.Series,
    date_mask: pd.Series,
    legend: LegendMeta | None = None,
    fig_title: str | None = None,
    metadata: dict[str, str | int | float | bool] | None = None,
) -> None:
    """Plot image locations and timeline for one, or more, groups.

    Parameters
    ----------
    output_path
        Path to save figure to.
    data
        Data to be plotted, must contain "longitude", "latitude"
        and "timestamp" columns. All columns should contains floats.
    location_mask
        Boolean mask for the rows of `data` which contain
        location data.
    date_mask
        Boolean mask for the rows of `data` which contain
        datetime data.
    legend
        Optional column details to color the plot data.
    fig_title
        Optional title to use for the whole figure.
    metadata
        Optional metadata to write on the figure.
    """
    if metadata is None:
        metadata = {}
    metadata["N Images"] = f"{len(data):,}"
    min_date: datetime.datetime = data["datetime"].min()
    max_date: datetime.datetime = data["datetime"].max()
    day_range = (max_date - min_date).days + 1
    unique_days = len(data["datetime"].dt.date.unique())

    metadata["Has Date"] = f"{date_mask.sum()} ({date_mask.sum() / len(date_mask):.1%})"
    metadata["Min Date"] = f"{min_date:%d/%m/%Y}"
    metadata["Max Date"] = f"{max_date:%d/%m/%Y}"
    metadata["Day Range"] = f"{day_range:,}"
    metadata["Unique Days"] = f"{unique_days:,} ({unique_days / day_range:.1%})"

    metadata["Has Coordinates"] = (
        f"{location_mask.sum():,} ({location_mask.sum() / len(location_mask):.1%})"
    )
    if not data["centroid_distance"].isna().all():
        metadata["Mean Distance (km)"] = _fmt_number(data["centroid_distance"].mean())
        metadata["Max Distance (km)"] = _fmt_number(data["centroid_distance"].max())
        metadata["Median Distance (km)"] = _fmt_number(data["centroid_distance"].median())

    fig = plt.figure(figsize=(15, 15))
    nrows, ncols = 2, 3
    _map_locations(
        fig.add_subplot(
            nrows,
            ncols,
            (1, 2),
        ),
        data[location_mask],
        legend=legend,
    )
    _plot_timeline(fig.add_subplot(nrows, ncols, (4, 5)), data[date_mask], legend=legend)

    table = fig.add_subplot(nrows, ncols, (3, 6))
    table.table(
        [[i, j] for i, j in metadata.items()],
        loc="center",
        bbox=[0, 0, 1, 1],
    )
    table.set_axis_off()

    if fig_title is not None:
        fig.suptitle(fig_title)

    fig.set_layout_engine("tight")
    if output_path.suffix == "":
        output_path = output_path.with_suffix(".pdf")
    fig.savefig(output_path)
    LOG.debug("Written: %s", output_path)
    plt.close(fig)


def _plot_3d(
    ax: mplot3d.Axes3D,
    data: pd.DataFrame,
    legend: LegendMeta | None = None,
) -> None:
    ax.set_title("Images by Location and Timestamp")
    if len(data) == 0:
        ax.text(0.5, 0.5, 0.5, "No rows of data", weight="bold", transform=ax.transAxes)
        return

    scatter = ax.scatter(
        data["longitude"],
        data["latitude"],
        data["timestamp"],
        c=None if legend is None else data[legend.column],
    )

    if legend is not None:
        ax.legend(*scatter.legend_elements(), title=legend.full_title)

    ax.set_zlabel("Datetime")
    ax.set_xlabel("Latitude")
    ax.set_ylabel("Longitude")

    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])


def _map_locations(
    ax: axes.Axes, data: pd.DataFrame, margin: float = 0.2, legend: LegendMeta | None = None
) -> None:
    ax.set_title("Map of Image Locations")
    if len(data) == 0:
        ax.text(0.5, 0.5, "No rows of data", weight="bold", transform=ax.transAxes)
        return

    limits = {}
    for col in ("longitude", "latitude"):
        min_ = data[col].min()
        max_ = data[col].max()
        if min_ == max_:
            min_ -= 0.1
            max_ += 0.1

        diff = abs(max_ - min_)
        limits[col] = (min_ - (diff * margin), max_ + (diff * margin))

    # Make Y min diff at least 60% of x min diff so the graph fills more space
    ratio = 0.6
    y_diff = abs(limits["latitude"][1] - limits["latitude"][0])
    x_diff = abs(limits["longitude"][1] - limits["longitude"][0])
    if y_diff < (ratio * x_diff):
        adjustment = (ratio * x_diff) - y_diff
        limits["latitude"] = (
            limits["latitude"][0] - (adjustment // 2),
            limits["latitude"][1] + (adjustment // 2),
        )
        y_diff = abs(limits["latitude"][1] - limits["latitude"][0])

    if x_diff * (ratio - 0.1) > y_diff:
        adjustment = (ratio * y_diff) - x_diff
        limits["longitude"] = (
            limits["longitude"][0] - (adjustment // 2),
            limits["longitude"][1] + (adjustment // 2),
        )

    scatter = ax.scatter(
        data["longitude"],
        data["latitude"],
        c=None if legend is None else data[legend.column],
    )
    if legend is not None:
        ax.legend(*scatter.legend_elements(), title=legend.full_title)

    ax.set_axis_off()
    ax.set_aspect("equal")
    ax.set_xlim(limits["longitude"])
    ax.set_ylim(limits["latitude"])

    try:
        cx.add_basemap(ax, source=cx.providers.OpenStreetMap.Mapnik, crs="EPSG:4326")
    except requests.exceptions.ConnectionError:
        LOG.exception("Failed getting base map")


def _plot_timeline(
    ax: axes.Axes, data: pd.DataFrame, legend: LegendMeta | None = None
) -> None:
    ax.set_title("Images by Timestamp")
    if len(data) == 0:
        ax.text(0.5, 0.5, "No rows of data", weight="bold", transform=ax.transAxes)
        return

    bins = 30
    if legend is None:
        ax.hist(data["timestamp"], bins=bins)

    else:
        labels = []
        datasets = []
        for group, group_data in data.groupby("group")["timestamp"]:
            labels.append(group)
            datasets.append(group_data.to_numpy())

        ax.hist(datasets, bins=bins, histtype="barstacked", label=labels)
        ax.legend(title=legend.full_title)

    locator = dates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(dates.AutoDateFormatter(locator))
    ax.xaxis.set_tick_params("major", rotation=45)


def _setup_logging(path: pathlib.Path) -> None:
    logger = logging.getLogger(__package__)
    logger.setLevel(logging.INFO)

    fmt = logging.Formatter(
        "{asctime} [{levelname:10.10}] {message}", style="{", datefmt="%H:%M"
    )

    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    console.setFormatter(fmt)
    logger.addHandler(console)

    fmt = logging.Formatter(
        "{asctime} {name:>15.15} [{levelname:10.10}] {message}",
        datefmt="%Y-%m-%d %H:%M:%S",
        style="{",
    )
    file = logging.FileHandler(path)
    file.setLevel(logging.DEBUG)
    file.setFormatter(fmt)
    logger.addHandler(file)


def main():
    base_folder = pathlib.Path("data/images")
    output_folder = base_folder.parent / "camsort-outputs"
    output_folder.mkdir(exist_ok=True)

    _setup_logging(output_folder / "camsort.log")

    media = find_media_files(base_folder)
    dump_json(output_folder / "media.json", media)

    group_images(
        [i for i in itertools.chain.from_iterable(media.values()) if isinstance(i, ImageFile)],
        output_folder / "image_locations.png",
    )

    found_paths = list(
        itertools.chain.from_iterable(
            i.paths for i in itertools.chain.from_iterable(media.values())
        )
    )
    others: dict[str, list[pathlib.Path]] = collections.defaultdict(list)
    for folder, _, filenames in base_folder.walk():
        for name in filenames:
            path = folder / name
            if path.suffix.lower() in (_IMAGE_SUFFIXES | _VIDEO_SUFFIXES):
                continue

            if path not in found_paths:
                others[path.suffix].append(path)

    dump_json(output_folder / "others.json", others)


if __name__ == "__main__":
    main()
