"""Regenerate the flash fixtures: python tests/data/flash/make_fixtures.py

Needs pymupdf and pymupdf-fonts (FiraGO), neither a PageIndex dependency. The
script fixtures have a title page and three 20pt headings over 11pt body lines.
The filing fixture has a vector chart followed by filing sections. Output is
byte-stable, so a regeneration leaves git clean.
"""
from pathlib import Path

import pymupdf

HERE = Path(__file__).parent

ZH = ["本公司致力于为客户提供高质量的产品和服务，持续推动技术创新与业务增长。",
      "报告期内，公司实现营业收入同比增长，主要得益于核心业务的稳步扩张。",
      "管理层将继续优化资源配置，加强风险管理，提升整体运营效率。",
      "未来公司将围绕战略目标，深化数字化转型，拓展新的市场机会。",
      "董事会对全体员工的辛勤付出表示衷心感谢，并对未来发展充满信心。"]
JA = ["当社は、お客様に高品質な製品とサービスを提供し、技術革新と事業成長を推進しています。",
      "当期において、当社の売上高は主力事業の着実な拡大により前年同期比で増加しました。",
      "経営陣は引き続き資源配分を最適化し、リスク管理を強化して業務効率を高めていきます。",
      "今後は戦略目標を軸にデジタル変革を深め、新たな市場機会の開拓を進めてまいります。",
      "取締役会は全従業員の努力に心より感謝し、今後の発展に自信を持っております。"]
HI = ["कंपनी ग्राहकों को उच्च गुणवत्ता वाले उत्पाद और सेवाएँ प्रदान करने के लिए प्रतिबद्ध है।",
      "रिपोर्टिंग अवधि में कंपनी की आय में मुख्य व्यवसाय के विस्तार के कारण वृद्धि हुई।",
      "प्रबंधन संसाधनों का अनुकूलन और जोखिम प्रबंधन को मजबूत करना जारी रखेगा।",
      "भविष्य में कंपनी रणनीतिक लक्ष्यों के अनुरूप डिजिटल परिवर्तन को गहरा करेगी।",
      "निदेशक मंडल सभी कर्मचारियों की कड़ी मेहनत के लिए हृदय से आभार व्यक्त करता है।"]
AR = ["تلتزم الشركة بتقديم منتجات وخدمات عالية الجودة لعملائها في جميع الأسواق.",
      "خلال فترة التقرير ارتفعت إيرادات الشركة بفضل التوسع المستمر في الأعمال الأساسية.",
      "ستواصل الإدارة تحسين توزيع الموارد وتعزيز إدارة المخاطر لرفع الكفاءة التشغيلية.",
      "في المستقبل ستعمق الشركة التحول الرقمي وفق أهدافها الاستراتيجية وتستكشف أسواقا جديدة.",
      "يتقدم مجلس الإدارة بخالص الشكر لجميع الموظفين على جهودهم ويثق بمستقبل الشركة."]

FIXTURES = {
    "zh_body_en_headings.pdf": ("china-s", ["公司年度报告", "Financial Review", "Risk Factors", "Business Outlook"], ZH),
    "ja_report.pdf": ("japan", ["年次報告書", "財務ハイライト", "リスク要因", "今後の見通し"], JA),
    "hi_report.pdf": ("figo", ["वार्षिक रिपोर्ट", "वित्तीय समीक्षा", "जोखिम कारक", "भविष्य की दिशा"], HI),
    "ar_report.pdf": ("figo", ["التقرير السنوي", "المراجعة المالية", "عوامل المخاطر", "التوقعات المستقبلية"], AR),
}


def build(font, headings, body):
    doc = pymupdf.Document()
    buffer = pymupdf.Font(font).buffer
    for heading in headings:
        page = doc.new_page(width=595, height=842)
        page.insert_font(fontname="f", fontbuffer=buffer)
        page.insert_text((72, 90), heading, fontsize=20, fontname="f")
        for row, line in enumerate(body):
            page.insert_text((72, 130 + 16 * row), line, fontsize=11, fontname="f")
    doc.subset_fonts()
    return doc.tobytes(garbage=4, deflate=True, no_new_id=True)


def build_chart_filing():
    doc = pymupdf.Document()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 90), "SKYLARK RETAIL ANNUAL REPORT", fontsize=20,
                     fontname="hebo")
    page.insert_text((72, 125), "Fiscal year ended January 29, 2022", fontsize=11,
                     fontname="helv")

    page = doc.new_page(width=595, height=842)
    page.insert_text((36, 55), "Stock Comparative Performance Graph", fontsize=11,
                     fontname="helv")
    page.insert_text((36, 78), "The graph below compares cumulative shareholder returns.",
                     fontsize=9, fontname="helv")
    caption = "COMPARISON OF 5 YEAR CUMULATIVE TOTAL RETURN"
    caption_x = (595 - pymupdf.get_text_length(caption, fontname="hebo", fontsize=16)) / 2
    page.insert_text((caption_x, 112), caption, fontsize=16, fontname="hebo")
    subtitle = "Skylark Retail and the Market Index"
    subtitle_x = (595 - pymupdf.get_text_length(subtitle, fontname="hebo", fontsize=16)) / 2
    page.insert_text((subtitle_x, 134), subtitle, fontsize=16, fontname="hebo")
    page.draw_line((72, 290), (540, 290), width=1)
    page.draw_line((72, 150), (72, 290), width=1)
    page.draw_polyline([(72, 270), (190, 245), (306, 215), (423, 185), (540, 155)],
                       color=(0, 0, 0), width=2)
    for x, year, value in zip((72, 190, 306, 423, 540),
                              (2017, 2018, 2019, 2020, 2021),
                              (100, 121, 145, 172, 208)):
        page.insert_text((x - 10, 310), str(year), fontsize=8, fontname="helv")
        page.insert_text((x - 8, 325), str(value), fontsize=8, fontname="helv")
    page.insert_text((36, 410),
                     "Item 7. Management's Discussion and Analysis.",
                     fontsize=16, fontname="hebo")
    for row, text in enumerate((
        "Management discusses the year's operating results and liquidity.",
        "Revenue increased as customer demand remained steady.",
        "Operating expenses reflect investments in stores and technology.",
        "Cash flows supported the company's planned capital spending.",
        "The discussion should be read with the financial statements.",
    )):
        page.insert_text((36, 445 + 16 * row), text, fontsize=11, fontname="helv")

    sections = (
        (8, "Financial Statements and Supplementary Data"),
        (9, "Changes in and Disagreements with Accountants"),
        (10, "Directors, Executive Officers and Corporate Governance"),
        (11, "Executive Compensation"),
        (12, "Security Ownership of Certain Beneficial Owners"),
        (13, "Certain Relationships and Related Transactions"),
        (14, "Principal Accountant Fees and Services"),
        (15, "Exhibits and Financial Statement Schedules"),
    )
    for item, title in sections:
        page = doc.new_page(width=595, height=842)
        page.insert_text((36, 55), f"Item {item}. {title}.", fontsize=16, fontname="hebo")
        for row in range(8):
            page.insert_text((36, 82 + 16 * row),
                             f"Supporting detail {row + 1} for the filing section.",
                             fontsize=11, fontname="helv")
    return doc.tobytes(garbage=4, deflate=True, no_new_id=True)


if __name__ == "__main__":
    for name, (font, headings, body) in FIXTURES.items():
        (HERE / name).write_bytes(build(font, headings, body))
        print(name)
    (HERE / "chart_caption_parent.pdf").write_bytes(build_chart_filing())
    print("chart_caption_parent.pdf")
