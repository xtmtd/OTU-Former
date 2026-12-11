"""Annotated UPGMA partition figures shared by ``cluster`` and ``annotate``.

These helpers draw the tree, partition and corrected-label panels. They live in
the delineation domain because ``delineation.annotate`` consumes them; keeping
them in ``cli.cluster`` forced a domain-to-CLI import. Matplotlib, seaborn,
numpy and scipy are imported inside the functions so importing this module never
loads a plotting backend.
"""

from __future__ import annotations

from pathlib import Path


def _contiguous_runs(indices):
    if len(indices) == 0:
        return
    block = [indices[0]]
    for idx in indices[1:]:
        if idx == block[-1] + 1:
            block.append(idx)
        else:
            yield block
            block = [idx]
    yield block


def _compute_clade_heights(z, ids: list[str]):
    n = len(ids)
    current_index = n
    clusters = {i: {ids[i]} for i in range(n)}
    heights = {}
    for row in z:
        a, b, height, _ = row
        a, b = int(a), int(b)
        clade = clusters[a] | clusters[b]
        if 1 < len(clade) < n:
            heights[frozenset(clade)] = height
        clusters[current_index] = clade
        current_index += 1
    return heights


def _compute_clade_y_positions(z, ids: list[str], leaf_order, y_lookup):
    n = len(ids)
    node_y = {i: y_lookup[i] for i in range(n)}
    clusters = {i: {ids[i]} for i in range(n)}
    clade_y = {}
    current = n
    for a, b, _, _ in z:
        a, b = int(a), int(b)
        clade = clusters[a] | clusters[b]
        y = 0.5 * (node_y[a] + node_y[b])
        if 1 < len(clade) < n:
            clade_y[frozenset(clade)] = y
        node_y[current] = y
        clusters[current] = clade
        current += 1
    return clade_y


def _annotate_supports(
    ax, support_dict, clade_heights, clade_y_positions, min_support=50.0
):
    if not support_dict:
        return
    x_min, x_max = ax.get_xlim()
    x_offset = 0.01 * (x_max - x_min)
    for clade, support in support_dict.items():
        if support < min_support:
            continue
        if clade not in clade_heights or clade not in clade_y_positions:
            continue
        x = clade_heights[clade]
        y = clade_y_positions[clade]
        ax.text(
            x + x_offset,
            y,
            f"{support:.0f}",
            ha="left",
            va="center",
            fontsize=7,
            color="darkred",
            clip_on=False,
        )


def _plot_partition_panel(
    ax_names,
    ax_parts,
    ordered_ids,
    partitions,
    leaf_order,
    tip_y_positions,
    bar_width=0.75,
    tip_text_x=0.98,
    tip_text_ha="right",
):
    import numpy as np
    import seaborn as sns
    from matplotlib.patches import Rectangle
    from matplotlib import transforms

    n_samples = len(ordered_ids)
    y_positions = [tip_y_positions[name] for name in ordered_ids]
    y_step = (y_positions[1] - y_positions[0]) if n_samples > 1 else 10.0
    top_label_y = min(y_positions) - 0.7 * abs(y_step)

    ax_names.axis("off")
    ax_names.set_xlim(0, 1)
    tip_transform = transforms.blended_transform_factory(
        ax_names.transAxes, ax_names.transData
    )
    for tip in ordered_ids:
        ax_names.text(
            tip_text_x,
            tip_y_positions[tip],
            tip,
            ha=tip_text_ha,
            va="center",
            fontsize=9,
            transform=tip_transform,
        )

    n_parts = len(partitions)
    if n_parts == 0:
        return

    padding = max(0.05, 0.04 * bar_width)
    ax_parts.set_xlim(-bar_width / 2 - padding, (n_parts - 1) + bar_width / 2 + padding)
    ax_parts.set_xticks([])
    ax_parts.set_yticks([])
    for spine in ax_parts.spines.values():
        spine.set_visible(False)

    bar_colors = sns.color_palette("tab20", max(20, n_parts * 2))
    for col_idx, (th, labels) in enumerate(partitions.items()):
        ordered_labels = np.asarray(labels)[leaf_order]
        cluster_ids = list(dict.fromkeys(ordered_labels))
        colors = {
            cid: bar_colors[i % len(bar_colors)] for i, cid in enumerate(cluster_ids)
        }
        cluster_sizes = {cid: int((ordered_labels == cid).sum()) for cid in cluster_ids}

        for cid in cluster_ids:
            idxs = np.where(ordered_labels == cid)[0]
            for block in _contiguous_runs(idxs):
                y0 = y_positions[block[0]] - abs(y_step) / 2.0
                height = abs(y_step) * len(block)
                rect = Rectangle(
                    (col_idx - bar_width / 2, y0),
                    bar_width,
                    height,
                    facecolor=colors[cid],
                    edgecolor="white",
                    linewidth=0.5,
                )
                ax_parts.add_patch(rect)
                ax_parts.text(
                    col_idx,
                    y0 + height / 2,
                    str(cluster_sizes[cid]),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if cluster_sizes[cid] > 1 else "black",
                )

        ax_parts.text(
            col_idx,
            top_label_y,
            f"{len(np.unique(labels))}\n{th:.3f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )


def _plot_corrected_cluster_panel(
    ax_corr,
    ordered_ids,
    tip_y_positions,
    corrected_labels,
    bar_width=0.08,
):
    import seaborn as sns
    from matplotlib.patches import Rectangle

    if len(ordered_ids) == 0:
        ax_corr.axis("off")
        return

    y_positions = [tip_y_positions[name] for name in ordered_ids]
    y_step = (y_positions[1] - y_positions[0]) if len(y_positions) > 1 else 10.0
    abs_step = abs(y_step)

    cluster_sequence = [corrected_labels.get(name, "") for name in ordered_ids]
    unique_clusters = list(dict.fromkeys(cluster_sequence))
    palette = sns.color_palette("tab20", max(20, len(unique_clusters)))
    color_map = {
        cid: palette[i % len(palette)] for i, cid in enumerate(unique_clusters)
    }

    ax_corr.set_xlim(0.0, 1.0)
    ax_corr.set_xticks([])
    ax_corr.set_yticks([])
    for spine in ax_corr.spines.values():
        spine.set_visible(False)

    bar_w = max(0.02, float(bar_width))
    bar_x = 0.0
    label_x = min(0.98, bar_x + bar_w + 0.03)

    run_start = 0
    for idx in range(1, len(ordered_ids) + 1):
        is_end = idx == len(ordered_ids)
        current_cid = corrected_labels.get(ordered_ids[run_start], "")
        next_cid = corrected_labels.get(ordered_ids[idx], "") if not is_end else None
        if not is_end and next_cid == current_cid:
            continue

        first_id = ordered_ids[run_start]
        last_id = ordered_ids[idx - 1]
        y0 = tip_y_positions[first_id] - abs_step / 2.0
        height = abs_step * (idx - run_start)
        rect = Rectangle(
            (bar_x, y0),
            bar_w,
            height,
            facecolor=color_map.get(current_cid, (0.8, 0.8, 0.8)),
            edgecolor="white",
            linewidth=0.3,
        )
        ax_corr.add_patch(rect)

        label_y = 0.5 * (tip_y_positions[first_id] + tip_y_positions[last_id])
        ax_corr.text(
            label_x,
            label_y,
            current_cid,
            ha="left",
            va="center",
            fontsize=8,
        )
        ax_corr.text(
            bar_x + bar_w / 2.0,
            label_y,
            str(idx - run_start),
            ha="center",
            va="center",
            fontsize=8,
            color="white" if (idx - run_start) > 1 else "black",
        )

        if not is_end:
            y_sep = tip_y_positions[ordered_ids[idx]] - abs_step / 2.0
            ax_corr.plot(
                [bar_x, bar_x + bar_w], [y_sep, y_sep], color="white", linewidth=0.8
            )
        run_start = idx


def _plot_upgma_partition_tree_panel(
    z,
    ids: list[str],
    partitions,
    out_path: Path,
    support_dict=None,
    bootstrap_cutoff=50.0,
    corrected_labels=None,
    corrected_bar_width=0.08,
    show_partitioning_bars=True,
    figure_width: float | None = None,
):
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    from matplotlib import transforms
    from scipy.cluster import hierarchy
    import numpy as np

    n_samples = len(ids)
    max_tip_chars = max((len(str(v)) for v in ids), default=8)
    max_corr_chars = max(
        (len(str(v)) for v in (corrected_labels.values() if corrected_labels else [])),
        default=6,
    )

    show_parts = bool(show_partitioning_bars and partitions)
    n_parts = len(partitions) if show_parts else 0
    partition_width = max(0.96, n_parts * 0.21) if show_parts else 0.0

    tip_text_x = 1.0
    tip_fontsize = 9
    corr_fontsize = 8
    base_fig_width = float(figure_width) if figure_width else 14.0
    fig_height = max(6, 0.25 * n_samples)

    def _measure_text_widths_in(texts, font_sizes):
        fig = plt.figure(figsize=(2, 2))
        artists = [
            fig.text(0.0, 0.0, text or "", fontsize=size, alpha=0.0)
            for text, size in zip(texts, font_sizes)
        ]
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        widths = [
            artist.get_window_extent(renderer=renderer).width / fig.dpi
            for artist in artists
        ]
        plt.close(fig)
        return widths

    if corrected_labels:
        max_tip = max((str(v) for v in ids), default="")
        max_corr = max((str(v) for v in corrected_labels.values()), default="")
        tip_w_in, tip_char_in, corr_w_in, _ = _measure_text_widths_in(
            [max_tip, "M", max_corr, "M"],
            [tip_fontsize, tip_fontsize, corr_fontsize, corr_fontsize],
        )

        gap_in = 1.5 * tip_char_in
        names_width_in = max(1.4, (tip_w_in + gap_in) / max(tip_text_x, 0.9))

        bar_w = max(0.02, float(corrected_bar_width))
        bar_x = 0.0
        label_x = min(0.98, bar_x + bar_w + 0.03)
        corr_width_in = max(0.55, (corr_w_in + 0.08) / max(0.2, (1.0 - label_x)))

        if show_parts:
            width_ratios = [names_width_in, corr_width_in, partition_width, 2.8]
        else:
            width_ratios = [names_width_in, corr_width_in, 2.8]
        avg_axis = sum(width_ratios) / len(width_ratios)
        wspace = max(0.0, min(0.1, gap_in / max(avg_axis, 1e-6)))
        fig_width = max(base_fig_width, sum(width_ratios))
        fig = plt.figure(figsize=(fig_width, fig_height))
        gs = gridspec.GridSpec(
            1, len(width_ratios), width_ratios=width_ratios, wspace=wspace
        )
        ax_tree = fig.add_subplot(gs[0, len(width_ratios) - 1])
    else:
        fig = plt.figure(figsize=(base_fig_width, fig_height))
        if show_parts:
            width_ratios = [1.4, partition_width, 2.8]
            wspace = 0.05
        else:
            width_ratios = [1.4, 2.8]
            wspace = 0.02
        gs = gridspec.GridSpec(
            1, len(width_ratios), width_ratios=width_ratios, wspace=wspace
        )
        ax_tree = fig.add_subplot(gs[0, len(width_ratios) - 1])

    dendro = hierarchy.dendrogram(
        z,
        labels=ids,
        orientation="right",
        color_threshold=0,
        no_labels=True,
        ax=ax_tree,
        above_threshold_color="C0",
    )

    leaf_order = dendro["leaves"]
    ordered_ids = [ids[i] for i in leaf_order]
    x_min, x_max = ax_tree.get_xlim()
    ax_tree.set_xlim(x_min, x_max + 0.08 * (x_max - x_min))

    y_step = 10
    y_positions = (y_step / 2) + y_step * np.arange(len(ordered_ids))
    y_lookup = {leaf_order[i]: y_positions[i] for i in range(len(leaf_order))}
    tip_y_positions = {ids[idx]: y_lookup[idx] for idx in leaf_order}

    def _plot_tip_names_only(ax_names_local) -> None:
        ax_names_local.axis("off")
        ax_names_local.set_xlim(0, 1)
        tip_transform = transforms.blended_transform_factory(
            ax_names_local.transAxes, ax_names_local.transData
        )
        for tip in ordered_ids:
            ax_names_local.text(
                tip_text_x,
                tip_y_positions[tip],
                tip,
                ha="right",
                va="center",
                fontsize=tip_fontsize,
                transform=tip_transform,
            )

    if corrected_labels:
        ax_names = fig.add_subplot(gs[0, 0], sharey=ax_tree)
        ax_corr = fig.add_subplot(gs[0, 1], sharey=ax_tree)
        ax_parts = fig.add_subplot(gs[0, 2], sharey=ax_tree) if show_parts else None
    else:
        ax_names = fig.add_subplot(gs[0, 0], sharey=ax_tree)
        ax_corr = None
        ax_parts = fig.add_subplot(gs[0, 1], sharey=ax_tree) if show_parts else None

    if show_parts and ax_parts is not None and partitions:
        _plot_partition_panel(
            ax_names,
            ax_parts,
            ordered_ids,
            partitions,
            leaf_order,
            tip_y_positions,
            tip_text_x=tip_text_x,
            tip_text_ha="right",
        )
    elif show_parts and ax_parts is not None:
        ax_names.axis("off")
        ax_parts.axis("off")
    else:
        _plot_tip_names_only(ax_names)

    if corrected_labels and ax_corr is not None:
        _plot_corrected_cluster_panel(
            ax_corr,
            ordered_ids,
            tip_y_positions,
            corrected_labels,
            bar_width=corrected_bar_width,
        )

    ymin = y_positions[-1] + y_step
    ymax = y_positions[0] - y_step
    axes = [ax_names, ax_tree]
    if ax_parts is not None:
        axes.insert(1, ax_parts)
    if ax_corr is not None:
        axes.insert(1, ax_corr)
    for ax in axes:
        ax.set_ylim(ymin, ymax)

    ax_tree.set_xlabel("Distance")
    ax_tree.set_yticks([])
    for spine in ax_tree.spines.values():
        spine.set_visible(False)
    ax_tree.spines["bottom"].set_visible(True)

    if support_dict:
        clade_heights = _compute_clade_heights(z, ids)
        clade_y = _compute_clade_y_positions(z, ids, leaf_order, y_lookup)
        _annotate_supports(
            ax_tree, support_dict, clade_heights, clade_y, min_support=bootstrap_cutoff
        )

    fig.subplots_adjust(top=0.97, right=0.97, left=0.02)
    fig.savefig(out_path, format="pdf", bbox_inches="tight", dpi=150)
    plt.close(fig)


