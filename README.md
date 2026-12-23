<h1 align="center">UniPixie</h1>

<p align="center">
  <strong>Unified and Probabilistic 3D Physics Learning via Flow Matching</strong><br>
  CVPR 2026
</p>

<p align="center">
  Qilin&nbsp;Huang<sup>*</sup> &ensp;Quynh&nbsp;Anh&nbsp;Huynh<sup>*</sup> &ensp;Long&nbsp;Le<sup>*</sup> &ensp;Chen&nbsp;Wang<br>
  Chuhao&nbsp;Chen &ensp;Ryan&nbsp;Lucas &ensp;Eric&nbsp;Eaton &ensp;Lingjie&nbsp;Liu<br>
  <sub>* Equal contribution</sub>
</p>

<p align="center">
  <a href="https://unipixie.github.io/"><strong>Project</strong></a> &nbsp;·&nbsp;
  <a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Huang_UniPixie_Unified_and_Probabilistic_3D_Physics_Learning_via_Flow_Matching_CVPR_2026_paper.pdf"><strong>Paper</strong></a> &nbsp;·&nbsp;
  <a href="https://arxiv.org/abs/2606.05399"><strong>arXiv</strong></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/datasets/UniPixie/UniPixie"><strong>Dataset</strong></a> &nbsp;·&nbsp;
  <a href="https://drive.google.com/open?id=163Etubq2A0sU6pZClmFKgwNoV_KXLAnl"><strong>Checkpoint</strong></a>
</p>

<img width="100%" src="https://unipixie.github.io/static/images/teaser.png" alt="UniPixie predicts how 3D objects move across materials and simulators.">

**How would the same toy move if it were softer or stiffer?** UniPixie predicts a range of material properties from a 3D object. Choose a stiffness with `--alpha`, from soft (`0`) to stiff (`1`).

## Downloads

Extract both archives at the repository root.

| Resource | Download | Extracts to |
| --- | --- | --- |
| Model weights and settings | [Google Drive · 617 MB](https://drive.google.com/open?id=163Etubq2A0sU6pZClmFKgwNoV_KXLAnl) | `checkpoints/` |
| 41 sample objects | [Hugging Face · 12.8 GB](https://huggingface.co/datasets/UniPixie/UniPixie/resolve/main/validation/unipixie-val.tar.gz?download=true) | `data/` |

## Quick start

Use **Linux, Python 3.10 and an NVIDIA GPU** with a driver that supports CUDA 11.8.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e . "numpy<2"
python -c "import torch; print(torch.cuda.get_device_name())"
```

Once you see your GPU name, predict the soft and stiff versions of a toy.

```bash
id=bfee0f80067447f29cb96e2115df3fc9
unipixie infer --data data --object "$id" --predict-only
```

Open `outputs/<id>/` for `soft.npz` and `stiff.npz`. To try one setting, add `--alpha 0.35 --out single` to the command.

## More options

<details>
<summary>Render the toy with MPM</summary>

Keep the same environment. Install Git, FFmpeg, Xvfb, xauth, a C++ compiler and the CUDA 11.8 toolkit. Check `nvcc --version` before building.

```bash
python -m pip install setuptools==78.1.1 wheel
python -m pip install torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -e '.[mpm]'
python tools/setup_physgaussian.py --build
unipixie simulate --data data --pred "outputs/$id" --solver mpm --out replay
```

The setup script fetches and patches [PhysGaussian](https://github.com/XPandora/PhysGaussian). Look in `replay/mpm/` for both clips.

</details>

<details>
<summary>Render balls and toys with LBS or Spring-Gaus</summary>

Each renderer needs a separate Python 3.10 environment because its CUDA extensions differ. Use Git, FFmpeg, a C++ compiler and the matching CUDA toolkit.

- **LBS.** Run `python tools/setup_solvers.py lbs`. Follow [Vid2Sim setup](https://github.com/CzzzzH/Vid2Sim#setup) in `third_party/Vid2Sim` with PyTorch 2.3 and CUDA 12.1. Keep the final alpha-output rasterizer and put `ckpt_lbs_template.pth` in its `checkpoints/` folder.
- **Spring-Gaus.** Run `python tools/setup_solvers.py spring`. In `third_party/Spring-Gaus`, install [the dependencies](https://github.com/Colmar-zlicheng/Spring-Gaus) and build both extensions. We used PyTorch 2.2, CUDA 11.8 and PyTorch3D 0.7.8.

In the main environment, set `UNIPIXIE_LBS_PYTHON` or `UNIPIXIE_SPRING_PYTHON` to the Python executable in the selected solver environment. Use the MPM replay command above with `--solver lbs` or `--solver spring`.

</details>

<details>
<summary>Evaluate all 41 objects</summary>

Run `unipixie eval --data data` to write material accuracy and property errors to `outputs/metrics.json`.

</details>

<details>
<summary>Train on the full dataset</summary>

Follow the [training guide](https://huggingface.co/datasets/UniPixie/UniPixie/blob/main/train/README.md) to prepare `dataset/`. Run `unipixie train --data dataset --out runs/train` and load the result with `--ckpt runs/train/unipixie.pth`.

</details>

## Citation

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{Huang_2026_CVPR,
  title     = {UniPixie: Unified and Probabilistic 3D Physics Learning via Flow Matching},
  author    = {Huang, Qilin and Huynh, Quynh Anh and Le, Long and Wang, Chen and
               Chen, Chuhao and Lucas, Ryan and Eaton, Eric and Liu, Lingjie},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026},
  pages     = {19907--19916}
}
```

</details>

## License

UniPixie code is licensed under [MIT](LICENSE). The [checkpoint](https://drive.google.com/open?id=163Etubq2A0sU6pZClmFKgwNoV_KXLAnl) is available for noncommercial use under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Please credit the UniPixie authors and indicate any changes.

Data retain their [individual licenses](https://huggingface.co/datasets/UniPixie/UniPixie/blob/main/LICENSE.md). Keep the [training](https://huggingface.co/datasets/UniPixie/UniPixie/blob/main/attribution/train.jsonl) and [validation](https://huggingface.co/datasets/UniPixie/UniPixie/blob/main/attribution/val.jsonl) credits with the data.

Third-party code keeps its own terms. See [Pixie](third_party/patches/Pixie.LICENSE), [Spring-Gaus](third_party/patches/Spring-Gaus.LICENSE), [Vid2Sim](https://github.com/CzzzzH/Vid2Sim/blob/main/LICENSE) and [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md). The UniPixie license does not cover upstream [PhysGaussian](https://github.com/XPandora/PhysGaussian) code.
