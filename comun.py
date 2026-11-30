from pathlib import Path
import csv
import hashlib
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
MODELO = BASE / "papas_resnet18.pt"


def abrir_foto(origen):
    with Image.open(origen) as imagen:
        if imagen.format not in {"JPEG", "PNG", "WEBP"}:
            raise ValueError("Usa una foto JPG, PNG o WebP.")
        if imagen.width * imagen.height > 24_000_000:
            raise ValueError("Reduce la foto a menos de 24 megapíxeles.")
        return ImageOps.exif_transpose(imagen).convert("RGB")


def leer_manifest(ruta):
    grupos, archivos, filas = {}, set(), []
    with ruta.open(encoding="utf-8-sig", newline="") as entrada:
        lector = csv.DictReader(entrada)
        campos = {"ejemplar_id", "variedad", "particion", "ruta"}
        if not campos.issubset(lector.fieldnames or []):
            raise ValueError("Faltan columnas: " + ", ".join(sorted(campos)))
        for n, fila in enumerate(lector, 2):
            ejemplar, variedad, parte, foto = (fila[k].strip() for k in ("ejemplar_id", "variedad", "particion", "ruta"))
            if not all([ejemplar, variedad, foto]) or parte not in {"train", "val", "test", "shift", "ood"}:
                raise ValueError(f"Fila {n}: registro incompleto o partición incorrecta.")
            if grupos.setdefault(ejemplar, (variedad, parte)) != (variedad, parte):
                raise ValueError(f"Fila {n}: revisa la variedad y partición del ejemplar {ejemplar}.")
            archivo = (ruta.parent / foto).resolve()
            firma = hashlib.sha256(archivo.read_bytes()).digest()
            if firma in archivos:
                raise ValueError(f"Fila {n}: la foto está duplicada.")
            archivos.add(firma)
            abrir_foto(archivo)
            filas.append((archivo, variedad, parte))
    catalogo = sorted({v for _, v, p in filas if p == "train"})
    if len(catalogo) < 2:
        raise ValueError("Incluye al menos dos variedades en entrenamiento.")
    for p in ("val", "test"):
        if {v for _, v, s in filas if s == p} != set(catalogo):
            raise ValueError(f"Incluye cada variedad del catálogo en {p}, con ejemplares distintos.")
    for _, v, p in filas:
        if (p == "ood") == (v in catalogo):
            raise ValueError(f"Revisa la variedad {v} en la partición {p}.")
    return filas, catalogo


def transformar(entrenamiento=False):
    from torchvision import transforms as T
    pasos = [T.Resize((224, 224), antialias=True)]
    if entrenamiento:
        pasos.append(T.RandomHorizontalFlip())
    return T.Compose(pasos + [T.ToTensor(), T.Normalize([.485, .456, .406], [.229, .224, .225])])


def crear_red(clases, preentrenada=False):
    from torch import nn
    from torchvision.models import resnet18, ResNet18_Weights
    red = resnet18(weights=ResNet18_Weights.DEFAULT if preentrenada else None)
    red.requires_grad_(False)
    red.fc = nn.Linear(red.fc.in_features, len(clases))
    return red


def metricas(registros, clases):
    k = len(clases)
    matriz = [[0] * k for _ in clases]
    for real, predicha, _ in registros:
        matriz[real][predicha] += 1
    f1 = []
    por_clase = {}
    for i, nombre in enumerate(clases):
        vp = matriz[i][i]
        reales = sum(matriz[i])
        predichas = sum(fila[i] for fila in matriz)
        f1.append(2 * vp / max(1, reales + predichas))
        por_clase[nombre] = dict(precision=vp/max(1,predichas), sensibilidad=vp/max(1,reales), f1=f1[-1], fotos=reales)
    return dict(exactitud=sum(matriz[i][i] for i in range(k))/len(registros),
                f1_macro=sum(f1)/k, por_clase=por_clase, matriz=matriz)


def elegir_umbral(registros, meta):
    # Mayor cobertura que alcanza el acierto solicitado en validación.
    orden = sorted(registros, key=lambda r: -r[2])
    aciertos, umbral = 0, None
    for i, (real, predicha, confianza) in enumerate(orden, 1):
        aciertos += real == predicha
        if i < len(orden) and orden[i][2] == confianza:
            continue
        if aciertos / i >= meta:
            umbral = confianza
    return umbral
