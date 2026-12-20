"""Shared constants, locked relation schema, inverse map, and error taxonomy."""

from __future__ import annotations

RANDOM_SEED = 42
DEFAULT_HOI_START = 39
DEFAULT_HOI_END = 70

# 12 locked relation labels adapted from the project plan (1.docx) for Thủy Hử (CPR_06)
VALID_RELATIONS: list[str] = [
    "thuoc_the_luc",             # belongs to faction/group/state (Lương Sơn Bạc, Triều đình nhà Tống, ...)
    "giu_chuc_vu",               # holds rank/office/title/nickname role
    "quan_he_gia_dinh",          # family / marriage / sworn brotherhood
    "thay_hoac_phu_ta_cua",      # teacher / disciple / advisor / subordinate
    "lien_minh_voi",             # allies / joins forces with
    "doi_dau_voi",               # opposes / fights / battles against
    "dung_ke_voi",               # uses stratagem / deceives / spies against
    "cuu_giup_hoac_thu_nap",     # rescues / shelters / recruits
    "phan_boi_hoac_giet_bat",    # betrays / captures / kills / reports
    "sai_su_hoac_giao_nhiem_vu", # sends / orders / assigns mission to
    "dien_ra_tai",               # event or residence takes place at location
    "xuat_hien_trong_hoi",       # appears / participates in chapter
]

VALID_RELATION_SET: set[str] = set(VALID_RELATIONS)

# Semantic inverse relation labels (r^-1) used when use_inverse=True
INVERSE_RELATION_MAP: dict[str, str] = {
    "thuoc_the_luc": "co_thanh_vien",
    "giu_chuc_vu": "chuc_vu_cua",
    "quan_he_gia_dinh": "quan_he_gia_dinh",
    "thay_hoac_phu_ta_cua": "duoc_phu_ta_hoac_day_boi",
    "lien_minh_voi": "lien_minh_voi",
    "doi_dau_voi": "doi_dau_voi",
    "dung_ke_voi": "bi_dung_ke_boi",
    "cuu_giup_hoac_thu_nap": "duoc_cuu_giup_hoac_thu_nap_boi",
    "phan_boi_hoac_giet_bat": "bi_phan_boi_hoac_giet_bat_boi",
    "sai_su_hoac_giao_nhiem_vu": "nhan_nhiem_vu_tu",
    "dien_ra_tai": "la_noi_dien_ra_cua",
    "xuat_hien_trong_hoi": "co_su_xuat_hien_cua",
}

# Fallback mapping to normalize minor LLM label drift (including legacy plan label thuoc_nuoc)
RELATION_FALLBACK_MAP: dict[str, str] = {
    "thuoc_nuoc": "thuoc_the_luc",
    "thuoc_phe": "thuoc_the_luc",
    "gia_nhap": "thuoc_the_luc",
    "la_thanh_vien_cua": "thuoc_the_luc",
    "lam_chuc": "giu_chuc_vu",
    "chuc_vu": "giu_chuc_vu",
    "biet_hieu": "giu_chuc_vu",
    "anh_em": "quan_he_gia_dinh",
    "vo_chong": "quan_he_gia_dinh",
    "cha_con": "quan_he_gia_dinh",
    "ket_nghia": "quan_he_gia_dinh",
    "phu_ta": "thay_hoac_phu_ta_cua",
    "quan_su_cua": "thay_hoac_phu_ta_cua",
    "thuoc_ha_cua": "thay_hoac_phu_ta_cua",
    "de_tu_cua": "thay_hoac_phu_ta_cua",
    "hop_tac_voi": "lien_minh_voi",
    "ket_dong_minh_voi": "lien_minh_voi",
    "danh_nhau_voi": "doi_dau_voi",
    "tan_cong": "doi_dau_voi",
    "chong_lai": "doi_dau_voi",
    "lap_muu_voi": "dung_ke_voi",
    "lua_doi": "dung_ke_voi",
    "bay_ke_voi": "dung_ke_voi",
    "cuu": "cuu_giup_hoac_thu_nap",
    "thu_nap": "cuu_giup_hoac_thu_nap",
    "chieu_hang": "cuu_giup_hoac_thu_nap",
    "giet": "phan_boi_hoac_giet_bat",
    "bat": "phan_boi_hoac_giet_bat",
    "phan_boi": "phan_boi_hoac_giet_bat",
    "to_cao": "phan_boi_hoac_giet_bat",
    "sai": "sai_su_hoac_giao_nhiem_vu",
    "giao_nhiem_vu": "sai_su_hoac_giao_nhiem_vu",
    "ra_lenh_cho": "sai_su_hoac_giao_nhiem_vu",
    "xay_ra_tai": "dien_ra_tai",
    "o_tai": "dien_ra_tai",
    "den": "dien_ra_tai",
    "xuat_hien_o": "xuat_hien_trong_hoi",
}

RELATION_DESCRIPTIONS_VI: dict[str, str] = {
    "thuoc_the_luc": "thuộc phe/thế lực (vd: Lương Sơn Bạc, Triều đình nhà Tống, Chúc Gia Trang, Tăng Đầu Thị, Phủ Đại Danh)",
    "giu_chuc_vu": "giữ chức vụ, tước hiệu hoặc vai trò (vd: Trại chủ, Quân sư, Tri phủ, Đô đầu, Giáo đầu)",
    "quan_he_gia_dinh": "quan hệ gia đình, hôn nhân hoặc huynh đệ kết nghĩa",
    "thay_hoac_phu_ta_cua": "là thầy, đệ tử, quân sư, phó tướng hoặc thuộc hạ trực tiếp của ai",
    "lien_minh_voi": "liên minh, hợp sức, đồng lòng với ai/thế lực nào",
    "doi_dau_voi": "đối đầu, giao chiến, tấn công hoặc thù địch với ai/thế lực nào",
    "dung_ke_voi": "dùng mưu kế, lừa gạt, giả dạng hoặc nội gián đối với ai/thế lực nào",
    "cuu_giup_hoac_thu_nap": "cứu giúp, che chở, giải vây, thu nạp hoặc chiêu hàng ai",
    "phan_boi_hoac_giet_bat": "phản bội, tố cáo, bắt giữ, đánh chết hoặc giết hại ai",
    "sai_su_hoac_giao_nhiem_vu": "sai phái, giao nhiệm vụ, cử đi hoặc ra lệnh cho ai",
    "dien_ra_tai": "sự kiện xảy ra tại địa điểm nào, hoặc nhân vật đóng/trú tại nơi nào",
    "xuat_hien_trong_hoi": "xuất hiện hoặc tham gia sự kiện chính trong Hồi nào",
}

# 7 error categories adapted from 1.docx for qualitative Error Analysis
ERROR_TAXONOMY: list[str] = [
    "Entity Title/Alias Confusion",
    "Temporal State Error",
    "Triplet Extraction Error",
    "Hop Drift / Retrieval Noise",
    "Early Stop",
    "Reasoning / Hallucination",
    "Text/Alignment Artifacts",
]

# Balanced 4-member chapter sharding across the 32 chapters (Hồi 39–70)
MEMBER_SHARDS: dict[str, tuple[int, int]] = {
    "TV1": (39, 46),
    "TV2": (47, 54),
    "TV3": (55, 62),
    "TV4": (63, 70),
}

DEFAULT_HOP_TYPES: list[str] = [
    "2-hop-bridge",
    "3-hop-bridge",
    "comparison",
]
