import numpy as np
import skimage.io
import skimage.color
import skimage.transform
import scipy.ndimage
import warnings


############################################################
#  Вычисление ограничивающих рамок (bounding boxes) по маскам
############################################################

def extract_bboxes(mask):
    """
    Вычисляет ограничивающие рамки (bounding boxes) по заданным маскам.

    Параметры:
        mask: numpy массив [высота, ширина, количество_объектов],
              где каждый слой — бинарная маска одного объекта.

    Возвращает:
        массив рамок размером [количество_объектов, (y1, x1, y2, x2)].
    """
    boxes = np.zeros([mask.shape[-1], 4], dtype=np.int32)
    for i in range(mask.shape[-1]):
        m = mask[:, :, i]
        horizontal = np.where(np.any(m, axis=0))[0]
        vertical = np.where(np.any(m, axis=1))[0]
        if horizontal.shape[0]:
            x1, x2 = horizontal[[0, -1]]
            y1, y2 = vertical[[0, -1]]
            x2 += 1
            y2 += 1
        else:
            # Если объект не найден — рамка пустая
            x1, x2, y1, y2 = 0, 0, 0, 0
        boxes[i] = np.array([y1, x1, y2, x2])
    return boxes.astype(np.int32)


############################################################
#  Масштабирование изображений и масок
############################################################

def resize_image(image, min_dim=None, max_dim=None, mode="square"):
    """
    Изменяет размер изображения, сохраняя пропорции.

    Параметры:
        image: входное изображение (numpy массив)
        min_dim: минимальная сторона после масштабирования
        max_dim: максимальная сторона (для режима "square")
        mode:
            "square" — делает изображение квадратным с паддингом (по умолчанию)
            "none" — не изменяет изображение

    Возвращает:
        resized_image — масштабированное изображение
        window — координаты полезной области
        scale — коэффициент масштабирования
        padding — добавленные поля (паддинг)
    """
    image_dtype = image.dtype
    h, w = image.shape[:2]
    window = (0, 0, h, w)
    scale = 1
    padding = [(0, 0), (0, 0), (0, 0)]

    if mode == "none":
        return image, window, scale, padding

    # Определяем масштаб
    if min_dim:
        scale = max(1, min_dim / min(h, w))
    if max_dim and mode == "square":
        if round(max(h, w) * scale) > max_dim:
            scale = max_dim / max(h, w)

    # Масштабируем изображение
    if scale != 1:
        image = skimage.transform.resize(
            image, (round(h * scale), round(w * scale)),
            order=1, mode="constant", preserve_range=True)

    # Добавляем паддинг, чтобы сделать квадрат
    if mode == "square":
        h, w = image.shape[:2]
        top = (max_dim - h) // 2
        bottom = max_dim - h - top
        left = (max_dim - w) // 2
        right = max_dim - w - left
        padding = [(top, bottom), (left, right), (0, 0)]
        image = np.pad(image, padding, mode='constant', constant_values=0)
        window = (top, left, h + top, w + left)

    return image.astype(image_dtype), window, scale, padding


def resize_mask(mask, scale, padding):
    """
    Масштабирует маску тем же образом, что и изображение.

    Параметры:
        mask: [высота, ширина, количество_объектов]
        scale: коэффициент масштабирования
        padding: отступы вида [(top, bottom), (left, right), (0, 0)]

    Возвращает:
        масштабированную маску
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mask = scipy.ndimage.zoom(mask, zoom=[scale, scale, 1], order=0)
    mask = np.pad(mask, padding, mode='constant', constant_values=0)
    return mask


############################################################
#  Уменьшение и восстановление масок (mini masks)
############################################################

def minimize_mask(bbox, mask, mini_shape):
    """
    Уменьшает размер масок до компактной формы (mini mask),
    чтобы экономить память при обучении.

    Параметры:
        bbox: рамки объектов [(y1, x1, y2, x2)]
        mask: [высота, ширина, количество_объектов]
        mini_shape: желаемый размер уменьшенной маски (например (56, 56))

    Возвращает:
        mini_mask — уменьшенные маски
    """
    mini_mask = np.zeros(mini_shape + (mask.shape[-1],), dtype=bool)
    for i in range(mask.shape[-1]):
        m = mask[:, :, i].astype(bool)
        y1, x1, y2, x2 = bbox[i][:4]
        m = m[y1:y2, x1:x2]
        if m.size == 0:
            continue
        m = skimage.transform.resize(m, mini_shape, order=1, mode="constant")
        mini_mask[:, :, i] = np.around(m).astype(bool)
    return mini_mask


def expand_mask(bbox, mini_mask, image_shape):
    """
    Восстанавливает уменьшенные маски (mini masks) до исходного размера.

    Параметры:
        bbox: рамки объектов [(y1, x1, y2, x2)]
        mini_mask: [mini_h, mini_w, количество_объектов]
        image_shape: форма исходного изображения

    Возвращает:
        mask — восстановленные маски исходного размера
    """
    mask = np.zeros(image_shape[:2] + (mini_mask.shape[-1],), dtype=bool)
    for i in range(mask.shape[-1]):
        m = mini_mask[:, :, i]
        y1, x1, y2, x2 = bbox[i][:4]
        h = y2 - y1
        w = x2 - x1
        m = skimage.transform.resize(m, (h, w), order=1, mode="constant")
        mask[y1:y2, x1:x2, i] = np.around(m).astype(bool)
    return mask


############################################################
#  Восстановление маски после предсказания модели
############################################################

def unmold_mask(mask, bbox, image_shape):
    """
    Преобразует маску, выданную моделью, обратно в формат
    полного изображения (вставляет её в соответствующий bbox).

    Параметры:
        mask: [h, w] — маска, выданная моделью (например, 28x28)
        bbox: [y1, x1, y2, x2] — координаты области на изображении
        image_shape: форма исходного изображения

    Возвращает:
        full_mask — маска, восстановленная до исходных размеров
    """
    threshold = 0.5
    y1, x1, y2, x2 = bbox
    mask = skimage.transform.resize(mask, (y2 - y1, x2 - x1), order=1, mode="constant")
    mask = np.where(mask >= threshold, 1, 0).astype(bool)

    full_mask = np.zeros(image_shape[:2], dtype=bool)
    full_mask[y1:y2, x1:x2] = mask
    return full_mask


############################################################
#  Базовый класс для работы с датасетом
############################################################

class Dataset:
    """
    Базовый класс для управления изображениями и масками.
    Используется для подготовки данных к обучению модели.
    """

    def __init__(self):
        self.image_info = []
        self.class_info = [{"source": "", "id": 0, "name": "BG"}]

    def add_class(self, source, class_id, class_name):
        """Добавляет новый класс (например: 'здание', 'дерево' и т.д.)."""
        for info in self.class_info:
            if info['source'] == source and info["id"] == class_id:
                return
        self.class_info.append({
            "source": source,
            "id": class_id,
            "name": class_name,
        })

    def add_image(self, source, image_id, path, **kwargs):
        """Добавляет информацию об изображении (путь, метаданные и т.д.)."""
        image_info = {
            "id": image_id,
            "source": source,
            "path": path,
        }
        image_info.update(kwargs)
        self.image_info.append(image_info)

    def load_image(self, image_id):
        """Загружает изображение по ID и преобразует его в RGB-формат."""
        image = skimage.io.imread(self.image_info[image_id]['path'])
        if image.ndim != 3:
            image = skimage.color.gray2rgb(image)
        if image.shape[-1] == 4:
            image = image[..., :3]
        return image
