import os
import numpy as np
from PIL import Image
from torchvision import transforms
import grpc
import tritonclient.grpc.aio as grpcclient
from tritonclient.grpc import service_pb2, service_pb2_grpc
from tritonclient.utils import triton_to_np_dtype
import base64
from io import BytesIO


class InferenceModule:
    def __init__(self) -> None:
        """Инициализация grpc клиента для работы с Triton"""
        # LocalHost с grpc
        self.url = os.environ.get("TRITON_SERVER_URL", "127.0.0.1:8001")
        self.triton_client = grpcclient.InferenceServerClient(url=self.url)

    async def infer_image(
        self,
        img: str,
        model_name: str = "classifier_onnx",
    ) -> dict:
        """
        Инференс модели на изображении.

        Args:
            img (str): Base64 закодированное изображение.
            model_name (str): Имя модели, котору. нужно вызвать.

        Returns:
            dict: ID класса, логит.
        """
        # Получение инофрмации о том, какой тип данных ждет модель из конфига
        model_meta, model_config = self.parse_model_metadata(model_name)
        shape = model_meta.inputs[0].shape
        channels, height, width = shape[1:]
        dtype = model_meta.inputs[0].datatype

        # Подготовка изображения
        img = self.preprocess_image_torchvision(img)  # или preprocess_image_pil

        # Создание входа для Triton (тут одно изображение, но можно и батч делать)
        inputs = [grpcclient.InferInput(model_meta.inputs[0].name, [1, channels, height, width], dtype)]
        inputs[0].set_data_from_numpy(img.astype(triton_to_np_dtype(dtype)))

        # Объект выхода
        outputs = [grpcclient.InferRequestedOutput(model_meta.outputs[0].name)]

        # Запуск инференса
        results = await self.triton_client.infer(
            model_name=model_name,
            inputs=inputs,
            outputs=outputs,
        )

        # Обработка выхода
        output = results.as_numpy(model_meta.outputs[0].name)[0]
        cls_idx = np.argmax(output)
        cls_logit = output[cls_idx]

        return {"class_id": int(cls_idx), "logit": float(cls_logit)}

    def parse_model_metadata(self, model_name: str) -> object:
        """
        Парсинг файла конфига модели.

        Args:
            model_name (str): Имя модели.

        Returns:
            tuple: Метадата и конфигуркция модели.
        """
        channel = grpc.insecure_channel(self.url)
        grpc_stub = service_pb2_grpc.GRPCInferenceServiceStub(channel)
        metadata_request = service_pb2.ModelMetadataRequest(name=model_name)
        metadata_response = grpc_stub.ModelMetadata(metadata_request)

        config_request = service_pb2.ModelConfigRequest(name=model_name)
        config_response = grpc_stub.ModelConfig(config_request)

        return metadata_response, config_response

    def preprocess_image_pil(
        self,
        img: str,
    ) -> np.ndarray:
        """
        Подготовка изображения через PIL.

        Args:
            img (str): Base64 encoded image string.

        Returns:
            np.ndarray: Изображение в NumPy.
        """
        # Декодировка изображения
        pil_img = self.decode_img(img)

        # Подготовка изображения как в обучении
        resized_img = pil_img.resize((256, 256), Image.BILINEAR)
        cropped_img = self.center_crop(resized_img, 224, 224)

        np_img = np.array(cropped_img).astype(np.float32)

        normalized_img = (np_img / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])

        # Транспонирование в формат NCHW
        ordered_img = np.transpose(normalized_img, (2, 0, 1))

        # Добавление размерности батча
        batched_img = np.expand_dims(ordered_img, axis=0)

        return batched_img

    def preprocess_image_torchvision(
        self,
        img: str,
    ) -> np.ndarray:
        """
        Подготовка изображения через torchvision.

        Args:
            img (str): Base64 encoded image string.

        Returns:
            np.ndarray: Изображение в NumPy.
        """
        # Декодировка изображения
        pil_img = self.decode_img(img)

        # Пайплайн torchvision.transforms
        self.preprocess = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
        ])

        # Применение
        pil_img = self.preprocess(pil_img)

        pil_img = self.center_crop(pil_img, 224, 224)  

        np_img = np.array(pil_img).astype(np.float32)

        normalized_img = (np_img / 255.0 - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])

        # Транспонирование в формат NCHW
        ordered_img = np.transpose(normalized_img, (2, 0, 1))

        # Add batch dimension
        batched_img = np.expand_dims(ordered_img, axis=0)

        return batched_img

    @staticmethod
    def center_crop(img: Image.Image, width: int, height: int) -> Image.Image:
        """
        Центрированная обрезка изображения до указанного размера.

        Args:
            img (Image.Image): Исходное изображение.
            width (int): Требуемая ширина.
            height (int): Требуемая высота.

        Returns:
            Image.Image: Обрезанное изображение.
        """
        w, h = img.size  # Текущие размеры изображения
        left = (w - width) / 2
        top = (h - height) / 2
        right = (w + width) / 2
        bottom = (h + height) / 2

        return img.crop((left, top, right, bottom))

    @staticmethod
    def decode_img(img_base64: str) -> Image.Image:
        """
        Декодирует base64-строку в объект изображения PIL.

        Args:
            img_base64 (str): Base64-кодированная строка изображения.

        Returns:
            Image.Image: Объект изображения PIL.
        """
        # Удаляем префикс data URL, если он есть
        if img_base64.startswith("data:image/"):
            header, encoded = img_base64.split(",", 1)
        else:
            encoded = img_base64

        # Декодируем base64 в байты
        img_bytes = base64.b64decode(encoded)

        # Создаем объект BytesIO для чтения байтов
        img_buffer = BytesIO(img_bytes)

        # Открываем изображение с помощью PIL
        return Image.open(img_buffer).convert("RGB")
