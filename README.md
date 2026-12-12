# Реконструкция дома

## Запуск

```bash
git clone https://github.com/solomonalfred/3dcv_5hw.git
cd 3dcv_5hw
python3 view.py
```

Пересчёт по фотографиям курса и сохранённой привязке COLMAP

```bash
python3 -m pip install -r requirements.txt
python3 3d_cv_5_/matcher_comparison/wall_refinement/reconstruct_extended.py /путь/к/photos
```

## Результат

[Архив ZIP](https://github.com/solomonalfred/3dcv_5hw/releases/download/v1.1.0/3dcv_5hw_extended.zip) · [Модель GLB](https://github.com/solomonalfred/3dcv_5hw/releases/download/v1.1.0/house.glb) · [Облако PLY](https://github.com/solomonalfred/3dcv_5hw/releases/download/v1.1.0/house.ply)

![Исходная фотография дома](result/frame_00004.jpg)
