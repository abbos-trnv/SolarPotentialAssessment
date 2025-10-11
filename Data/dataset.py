from mrcnn import utils
import numpy as np

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from pycocotools import mask as maskUtils

import os


class MappingChallengeDataset(utils.Dataset):
    def load_dataset(self, dataset_dir, load_small=False, return_coco=True):
        """
        Загружает датасет, выпущенный для CrowdAI Mapping Challenge
        (https://www.crowdai.org/challenges/mapping-challenge)

        Параметры:
            - dataset_dir: корневая директория датасета (может указывать на train/val папку)
            - load_small: логическое значение, указывающее, нужно ли загружать аннотации для всех изображений
                          (False) или только небольшое подмножество (True)
        """
        self.load_small = load_small
        if self.load_small:
            annotation_path = os.path.join(dataset_dir, "annotation-small.json")
        else:
            annotation_path = os.path.join(dataset_dir, "annotation.json")

        image_dir = os.path.join(dataset_dir, "images")
        print("Путь к аннотациям:", annotation_path)
        print("Папка изображений:", image_dir)
        assert os.path.exists(annotation_path) and os.path.exists(image_dir)

        self.coco = COCO(annotation_path)
        self.image_dir = image_dir

        # Загружаем все классы (в этой версии только "Building")
        classIds = self.coco.getCatIds()

        # Загружаем все изображения
        image_ids = list(self.coco.imgs.keys())

        # Регистрируем классы
        for _class_id in classIds:
            self.add_class(
                "crowdai-mapping-challenge",
                _class_id,
                self.coco.loadCats(_class_id)[0]["name"]
            )

        # Регистрируем изображения
        for _img_id in image_ids:
            assert os.path.exists(os.path.join(image_dir, self.coco.imgs[_img_id]['file_name']))
            self.add_image(
                "crowdai-mapping-challenge",
                image_id=_img_id,
                path=os.path.join(image_dir, self.coco.imgs[_img_id]['file_name']),
                width=self.coco.imgs[_img_id]["width"],
                height=self.coco.imgs[_img_id]["height"],
                annotations=self.coco.loadAnns(
                    self.coco.getAnnIds(
                        imgIds=[_img_id],
                        catIds=classIds,
                        iscrowd=None
                    )
                )
            )

        if return_coco:
            return self.coco

    def load_mask(self, image_id):
        """
        Загружает маски объектов для заданного изображения.

        Эта функция конвертирует маску из формата COCO в бинарный массив
        формы [высота, ширина, количество_экземпляров].

        Параметры:
            - image_id: идентификатор изображения

        Возвращает:
            - masks: булев массив [высота, ширина, количество_экземпляров],
                     где каждый слой — отдельный объект
            - class_ids: одномерный массив идентификаторов классов для каждой маски
                         (в этом соревновании всегда один класс — "Building")
        """

        image_info = self.image_info[image_id]
        assert image_info["source"] == "crowdai-mapping-challenge"

        instance_masks = []
        class_ids = []
        annotations = self.image_info[image_id]["annotations"]

        # Формируем маску [высота, ширина, количество_экземпляров]
        # и список идентификаторов классов для каждого слоя
        for annotation in annotations:
            class_id = self.map_source_class_id(
                "crowdai-mapping-challenge.{}".format(annotation['category_id'])
            )
            if class_id:
                m = self.annToMask(annotation, image_info["height"], image_info["width"])
                # Пропускаем слишком маленькие объекты (площадь < 1 пикселя)
                if m.max() < 1:
                    continue

                # Игнорируем параметр "is_crowd" (в этой версии датасета он не используется)
                instance_masks.append(m)
                class_ids.append(class_id)

        # Объединяем маски в один массив
        if class_ids:
            mask = np.stack(instance_masks, axis=2)
            class_ids = np.array(class_ids, dtype=np.int32)
            return mask, class_ids
        else:
            # Если масок нет — вызываем метод из базового класса
            return super(MappingChallengeDataset, self).load_mask(image_id)

    def image_reference(self, image_id):
        """
        Возвращает ссылку (reference) на изображение.

        Обычно здесь возвращается URL, но в нашем случае просто ID.
        """
        return "crowdai-mapping-challenge::{}".format(image_id)

    # Следующие две функции заимствованы из pycocotools с небольшими изменениями.

    def annToRLE(self, ann, height, width):
        """
        Конвертирует аннотацию (многоугольник, неупакованный RLE или RLE)
        в формат RLE (Run-Length Encoding).

        Возвращает:
            объект RLE
        """
        segm = ann['segmentation']
        if isinstance(segm, list):
            # Полигон — один объект может состоять из нескольких частей
            # Объединяем все части в одну маску (RLE)
            rles = maskUtils.frPyObjects(segm, height, width)
            rle = maskUtils.merge(rles)
        elif isinstance(segm['counts'], list):
            # Неупакованный RLE
            rle = maskUtils.frPyObjects(segm, height, width)
        else:
            # Уже в формате RLE
            rle = ann['segmentation']
        return rle

    def annToMask(self, ann, height, width):
        """
        Конвертирует аннотацию (полигон, неупакованный RLE или RLE)
        в бинарную маску (numpy 2D массив).

        Возвращает:
            бинарную маску объекта (numpy массив)
        """
        rle = self.annToRLE(ann, height, width)
        m = maskUtils.decode(rle)
        return m
