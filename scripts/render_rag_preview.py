"""PDF 페이지의 표시 좌표를 읽거나 요청한 페이지를 PNG로 렌더링한다."""
import json
import sys
import pymupdf


def main():
    request = json.load(sys.stdin)
    with pymupdf.open(request['pdf']) as document:
        if request.get('page_layouts'):
            json.dump([
                dict(width=page.rect.width, height=page.rect.height,
                     transform=list(page.rotation_matrix))
                for page in document
            ], sys.stdout)
            return
        page = document[request['page'] - 1]
        for locator in request['locators']:
            if (locator.get('coordinate_space') != 'pymupdf_unrotated_page'
                    or locator.get('units') != 'pt'):
                continue
            page.draw_rect(pymupdf.Rect(locator['bbox']), color=(0.04, 0.58, 0.45),
                           fill=(0.14, 0.75, 0.57), fill_opacity=0.15, width=0.7,
                           overlay=True)
        sys.stdout.buffer.write(page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6),
                                               alpha=False).tobytes('png'))


if __name__ == '__main__':
    main()
