# Non-Autoregressive Coarse-to-Fine Video Captioning

PyTorch Implementation of the paper:

> **Non-Autoregressive Coarse-to-Fine Video Captioning (AAAI2021)**
>
> Bang Yang, Yuexian Zou\*, Fenglin Liu and Can Zhang.
>
> [[arXiv](https://arxiv.org/abs/1911.12018)] or [[aaai.org](https://ojs.aaai.org/index.php/AAAI/article/view/16421)]

## Thesis Implementation (ORG-NACF)

> **Implementasi Video Captioning Menggunakan Object Relational Graph dengan Pendekatan Non-Autoregressive**
>
> Muhammad Ilham Malik, S1 thesis, Universitas Pendidikan Indonesia, 2023.
>
> [[UPI Repository](https://repository.upi.edu/102713/)]

This repository is adapted from the original NACF codebase for the thesis above. It implements **ORG-NACF** (Object Relational Graph with Non-Autoregressive Coarse-to-Fine): an Object Relational Graph (ORG) module encodes Faster R-CNN object features and their pairwise relations, and the enhanced object features are injected into the decoder's inter-attention alongside the visual features. Object features are enabled through the `o` modality (`-m mio`, `--dim_o 1024`, `--feats_o_name`). This branch implements the thesis ORG-NACF architecture and is merged into `master`. In the thesis evaluation on MSR-VTT, ORG-NACF exceeds the state-of-the-art model on CIDEr and achieves ~7× faster inference than ORG-TRL (exact scores are in Chapter 4, pp. 157–166, of the thesis). Experimental branches `NACF-ORG-FirsInput` and `NACF-ORG-FirstInputColab` use a different flow and architecture (object features enter the decoder attention first; `NACF-ORG-FirsInput` also changes the ORG module) and are kept separate from `master`.

## Updates

**[2023]** Adapt the repository for ORG-NACF thesis research (thesis implementation branch, merged into `master`; see [Thesis Implementation](#thesis-implementation-org-nacf)).

**[30 Aug 2021]** Update the out-of-date links.

**[16 Jun 2021]** Add detailed instuctions for extracting 3D features of videos.

**[12 Mar 2021]** We have released the codebase, preprocessed data and pre-trained models. 

## Main Contribution
1. The first non-autoregressive decoding based method for video captioning.
2. A generation task of specific part of speech to alleviate the insufficient training of meanining words.
3. Visual word-driven flexiable decoding algorithms for caption generation.

## Content

- [Thesis Implementation (ORG-NACF)](#thesis-implementation-org-nacf)
- [Environment](#environment)
- [Basic Information](#basic-information)
- [Corpora/Feature Preparation](#corpora/feature-Preparation)
- [Pretrained Models](#pretrained-models)
- [Training](#training)
- [Testing](#testing)
- [Citation](#citation)
- [Acknowledgements](#Acknowledgements)


## Environment
we recommend you to use Anaconda to create a new environment:
```
conda create -n cap python==3.7
conda activate cap
pip install torch==1.6.0+cu101 torchvision==0.7.0+cu101 -f https://download.pytorch.org/whl/torch_stable.html
pip install tqdm psutil h5py PyYaml wget
pip install tensorboard==2.2.2 tensorboardX==2.1
```
Here we use `torch 1.6.0` based on `CUDA 10.1`. Another version of `torch` may also work.

**Note:** [config/Constants.py](config/Constants.py) defaults to `base_checkpoint_path = '/content/drive/MyDrive/Skripsi/BestModel/NACFORG/experiments'` and `base_data_path = '/content/Non-Autoregressive-Video-Captioning'`. Adjust both for your environment.


## Basic Information
1. supported datasets
- `Youtube2Text` (i.e., MSVD in the paper)
- `MSRVTT`

2. supported methods, whose configurations can be found in [config/methods.yaml](config/methods.yaml)
- `ARB`: autoregressive baseline
- `ARB2`: `ARB` w/ visual word generation 
- `NAB`: non-autoregressive baseline
- `NACF`: `NAB` w/ visual word generation & coarse-grained templates
- `ORG-NACF`: `NACF` + Object Relational Graph object features (see [Thesis Implementation](#thesis-implementation-org-nacf))

## Corpora/Feature Preparation
Preprocessed corpora and extracted features can be downloaded in the `VC_data` folder in [GoogleDrive](https://drive.google.com/drive/folders/1oieaYBCNw5sk3fi1cyorYxcMg2LIVXr8?usp=sharing) or [BaiduYun](https://pan.baidu.com/s/1AP3jfSOPcbHHktmHPXeo-w) (extract code `4k3i`).

* Following the structure below to place corpora and feature files:
    ```
    └── base_data_path
        ├── MSRVTT
        │   ├── feats
        │   │   ├── image_resnet101_imagenet_fps_max60.hdf5
        │   │   ├── motion_resnext101_kinetics_duration16_overlap8.hdf5
        │   │   └── object_fasterrcnn_imagenet_fps_max20.hdf5
        │   ├── info_corpus.pkl
        │   └── refs.pkl
        └── Youtube2Text
            ├── feats
            │   ├── image_resnet101_imagenet_fps_max60.hdf
            │   └── motion_resnext101_kinetics_duration16_overlap8.hdf5
            ├── info_corpus.pkl
            └── refs.pkl
    ```
**Please remember to modify `base_data_path` in [config/Constants.py](config/Constants.py)**


Alternatively, you can prepare data on your own (**Note:** some dependencies should be installed, e.g., `nltk`, `pretrainedmodels`).
1. Preprocessing corpora:
    ```
    python prepare_corpora.py --dataset Youtube2Text --sort_vocab
    python prepare_corpora.py --dataset MSRVTT --sort_vocab
    ```
2. Feature extraction:
* Downloading all video files of [Youtube2Text (MSVD)](http://www.cs.utexas.edu/users/ml/clamp/videoDescription/YouTubeClips.tar) and [MSRVTT](http://ms-multimedia-challenge.com/2017/dataset)
* Extracting frames
    ```
    python pretreatment/extract_frames_from_videos.py \
    --video_path $path_to_video_files \
    --frame_path $path_to_save_frames \
    --video_suffix mp4 \
    --frame_suffix jpg \
    --strategy 1 \
    --fps 5 \
    --vframes 60
    ```
    * `--video_suffix` is `mp4` For MSRVTT while `avi` for Youtube2Text. 
    * When extracting frames for Youtube2Text, please pass the argument `--info_path $base_data_path/Youtube2Text/info_corpus.pkl`, which will map video names to vids (e.g., `video0, ..., video1969`).
* Extracting image features
    ```
    python pretreatment/extract_image_feats_from_frames.py \
    --frame_path $path_to_load_frames \
    --feat_path $base_data_path/dataset_name \
    --feat_name image_resnet101_imagenet_fps_max60.hdf5 \
    --model resnet101 \
    --k 0 \
    --frame_suffix jpg \
    --gpu 3
    ```
* Extracting motion features (**Note**: we should extract all frames of videos in advance)
    ```
    python pretreatment/extract_frames_from_videos.py \
    --video_path $path_to_video_files \
    --frame_path $path_to_save_frames \
    --video_suffix mp4 \
    --frame_suffix jpg \
    --strategy 0
    ```
    * The rest part please refer to [this repository](https://github.com/yangbang18/video-classification-3d-cnn).

## Pretrained Models
We have provided the captioning models pre-trained on Youtube2Text (MSVD) and MSRVTT. Please refer to the `experiments` folder in [GoogleDrive](https://drive.google.com/drive/folders/1oieaYBCNw5sk3fi1cyorYxcMg2LIVXr8?usp=sharing) or [BaiduYun](https://pan.baidu.com/s/1ZMuoH_QDYjdXT2wVh5fjaw) (extract code `lkmu`).

* Following the structure below to place pre-trained models:
    ```
    └── base_checkpoint_path
        ├── MSRVTT
        │   ├── ARB
        │   │   └── best.pth.tar
        │   ├── ARB2
        │   │   └── best.pth.tar
        │   ├── NAB
        │   │   └── best.pth.tar
        │   └── NACF
        │       └── best.pth.tar
        └── Youtube2Text
    ```

**Please remember to modify `base_checkpoint_path` in [config/Constants.py](config/Constants.py)**



## Training 

```
python train.py --default --dataset `dataset_name` --method `method_name`
```
**Keypoints:** 
- The `--default` argument specifies some necessary settings related to the dataset and method. With this argument, `ARB` should be trained first before the training of `NAB` or `NACF` because `ARB` by default serves as a teacher to re-score the captions generated by `NAB` or `NACF`.
- After training, `train.py` will automatcally call `translate.py` to calculate the performance of the best model you have trained on validation and test sets. If you wanna teriminate this automatic call, pass the `--no_test` argument.
- To run the script on cpu, run with the `--no_cuda` argument.
- ORG-NACF uses the default modality `mio` (image + motion + object) and the object feature file `object_fasterrcnn_imagenet_fps_max20.hdf5`. If you use InceptionResNetV2 image features instead, pass `--dim_i 1536`.

**Examples:**
```
python train.py --default --dataset MSRVTT --method ARB
python train.py --default --dataset MSRVTT --method NACF
```

## Testing 
```
python translate.py --default --dataset `dataset_name` --method `method_name`
```

**Examples:**
```
# NACF w/o ct
python translate.py --default --dataset MSRVTT --method NACF

# NACF w/ ct
python translate.py --default --dataset MSRVTT --method NACF --use_ct

# NACF using different algorithms
python translate.py --default --dataset MSRVTT --method NACF --use_ct --paradigm mp
python translate.py --default --dataset MSRVTT --method NACF --use_ct --paradigm ef
python translate.py --default --dataset MSRVTT --method NACF --use_ct --paradigm l2r
```


## Citation
Please **[★star]** this repo and **[cite]** the following paper if you feel our code or models useful to your research:

```
@inproceedings{yang2021NACF,
  title={Non-Autoregressive Coarse-to-Fine Video Captioning}, 
  author={Yang, Bang and Zou, Yuexian and Liu, Fenglin and Zhang, Can},     
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  volume={35},
  number={4},
  pages={3119-3127},
  year={2021}
}
```

If you use the ORG-NACF implementation, please also cite the thesis:

```
Malik, M. I. (2023). *Implementasi Video Captioning Menggunakan Object Relational Graph dengan Pendekatan Non-Autoregressive* (S1 thesis). Universitas Pendidikan Indonesia. https://repository.upi.edu/102713/
```

## Acknowledgements
Code of the decoding part is based on [facebookresearch/Mask-Predict](https://github.com/facebookresearch/Mask-Predict).
