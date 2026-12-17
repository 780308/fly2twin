window.FLY2TWIN = {
  "assetPrefix": "",
  "assets": {},
  "offline": false,
  "run": "run_003",
  "recommended": "C0_RGB",
  "comparison": {
    "variant": "C1",
    "images": [
      {
        "label": "暖气片竖纹",
        "file": "images/extra_056_comparison.webp",
        "view": "extra_056"
      },
      {
        "label": "椅背与细杆",
        "file": "images/extra_029_comparison.webp",
        "view": "extra_029"
      },
      {
        "label": "桌沿遮挡",
        "file": "images/extra_070_comparison.webp",
        "view": "extra_070"
      },
      {
        "label": "书刊与显示器",
        "file": "images/extra_078_comparison.webp",
        "view": "extra_078"
      }
    ],
    "candidate": null,
    "arms": {
      "C0_RGB": {
        "n": 20,
        "psnr_db": 13.911899441104396,
        "lpips_alex": 0.45075338780879975,
        "rmse_8bit": 51.96193207315072
      },
      "C0_H2": {
        "n": 20,
        "psnr_db": 14.108108229324127,
        "lpips_alex": 0.4683337137103081,
        "rmse_8bit": 50.91076347724651
      },
      "C1_RGB": {
        "n": 20,
        "psnr_db": 14.69038276886686,
        "lpips_alex": 0.4524835512042046,
        "rmse_8bit": 47.633353693092744
      },
      "C1_H2": {
        "n": 20,
        "psnr_db": 14.739818167428146,
        "lpips_alex": 0.4612444877624512,
        "rmse_8bit": 47.37776742492743
      }
    },
    "pairs": {
      "C0_H2_vs_C0_RGB": {
        "psnr_gain_db": 0.19620878821973164,
        "lpips_change": 0.01758032590150832,
        "lpips_relative_improvement": -0.039002093776753885,
        "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
        "pass": false,
        "n": 20,
        "lower_lpips": 4,
        "higher_psnr": 17,
        "worst_lpips_change": {
          "view": "legacy_312",
          "region": "full",
          "psnr_gain_db": 0.2073735116992541,
          "lpips_change": 0.04854622483253479,
          "lpips_relative_improvement": -0.10850455392588558,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "best_lpips_change": {
          "view": "extra_078",
          "region": "full",
          "psnr_gain_db": 0.2446496384498129,
          "lpips_change": -0.025688529014587402,
          "lpips_relative_improvement": 0.05315514884618292,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "worst_psnr_change": {
          "view": "extra_039",
          "region": "full",
          "psnr_gain_db": -0.7167064192484442,
          "lpips_change": -0.016208648681640625,
          "lpips_relative_improvement": 0.037330842560477154,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "roi": {
          "psnr_gain_db": 0.22625172501227908,
          "lpips_change": -0.0053740814328193665,
          "lpips_relative_improvement": 0.010520187284907181,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false,
          "n": 8,
          "lower_lpips": 5,
          "higher_psnr": 5,
          "worst_lpips_change": {
            "view": "extra_029",
            "region": "毛绒玩具与椅背轮廓",
            "psnr_gain_db": 0.1338266738016216,
            "lpips_change": 0.026969939470291138,
            "lpips_relative_improvement": -0.07646823866791151,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_078",
            "region": "两册蓝色书刊封面、细字与桌面边缘",
            "psnr_gain_db": 0.626315561581718,
            "lpips_change": -0.04352003335952759,
            "lpips_relative_improvement": 0.11046969041343771,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": true
          },
          "worst_psnr_change": {
            "view": "extra_070",
            "region": "桌沿和显示器遮挡边界",
            "psnr_gain_db": -0.05553098887781083,
            "lpips_change": -0.01739281415939331,
            "lpips_relative_improvement": 0.024752477767108552,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "tail": {
          "views": [
            "extra_070",
            "extra_056",
            "extra_078",
            "extra_029"
          ],
          "psnr_gain_db": 0.16196800703026604,
          "lpips_change": 0.0027820318937301636,
          "lpips_relative_improvement": -0.005150902668110141,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false,
          "n": 4,
          "lower_lpips": 2,
          "higher_psnr": 3,
          "worst_lpips_change": {
            "view": "extra_029",
            "region": "full",
            "psnr_gain_db": 0.4051708916314727,
            "lpips_change": 0.03379005193710327,
            "lpips_relative_improvement": -0.0723014109860067,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_078",
            "region": "full",
            "psnr_gain_db": 0.2446496384498129,
            "lpips_change": -0.025688529014587402,
            "lpips_relative_improvement": 0.05315514884618292,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "worst_psnr_change": {
            "view": "extra_070",
            "region": "full",
            "psnr_gain_db": -0.04427030606777471,
            "lpips_change": -0.008723556995391846,
            "lpips_relative_improvement": 0.013731247446916983,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "center": {
          "psnr_gain_db": 0.15946622541117783,
          "lpips_change": 0.011599591374397256,
          "lpips_relative_improvement": -0.02922297583671623,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        }
      },
      "C1_RGB_vs_C0_RGB": {
        "psnr_gain_db": 0.7784833277624639,
        "lpips_change": 0.0017301633954048268,
        "lpips_relative_improvement": -0.0038383813459849717,
        "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
        "pass": false,
        "n": 20,
        "lower_lpips": 8,
        "higher_psnr": 20,
        "worst_lpips_change": {
          "view": "legacy_257",
          "region": "full",
          "psnr_gain_db": 0.19208923936062483,
          "lpips_change": 0.05215960741043091,
          "lpips_relative_improvement": -0.13784109288336702,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "best_lpips_change": {
          "view": "extra_039",
          "region": "full",
          "psnr_gain_db": 0.9600796635027269,
          "lpips_change": -0.06618428230285645,
          "lpips_relative_improvement": 0.15243189430249438,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": true
        },
        "worst_psnr_change": {
          "view": "legacy_257",
          "region": "full",
          "psnr_gain_db": 0.19208923936062483,
          "lpips_change": 0.05215960741043091,
          "lpips_relative_improvement": -0.13784109288336702,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "roi": {
          "psnr_gain_db": 1.2576622518196174,
          "lpips_change": -0.016873758286237717,
          "lpips_relative_improvement": 0.033031709621554196,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": true,
          "n": 8,
          "lower_lpips": 5,
          "higher_psnr": 8,
          "worst_lpips_change": {
            "view": "extra_029",
            "region": "毛绒玩具与椅背轮廓",
            "psnr_gain_db": 0.4154548471868651,
            "lpips_change": 0.023805350065231323,
            "lpips_relative_improvement": -0.06749563499638218,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_056",
            "region": "暖气片浅色纵向纹理",
            "psnr_gain_db": 4.732952850389907,
            "lpips_change": -0.08254444599151611,
            "lpips_relative_improvement": 0.16643164684906897,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": true
          },
          "worst_psnr_change": {
            "view": "extra_070",
            "region": "桌沿和显示器遮挡边界",
            "psnr_gain_db": 0.20423597353900114,
            "lpips_change": 0.0005279779434204102,
            "lpips_relative_improvement": -0.0007513886014230408,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "tail": {
          "views": [
            "extra_070",
            "extra_056",
            "extra_078",
            "extra_029"
          ],
          "psnr_gain_db": 0.9547112061169951,
          "lpips_change": -0.02807939052581787,
          "lpips_relative_improvement": 0.05198869499098932,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false,
          "n": 4,
          "lower_lpips": 4,
          "higher_psnr": 4,
          "worst_lpips_change": {
            "view": "extra_070",
            "region": "full",
            "psnr_gain_db": 0.4848699244338839,
            "lpips_change": -0.004159986972808838,
            "lpips_relative_improvement": 0.0065479953337570255,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_056",
            "region": "full",
            "psnr_gain_db": 1.7168209790042432,
            "lpips_change": -0.05565375089645386,
            "lpips_relative_improvement": 0.09687480287119148,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": true
          },
          "worst_psnr_change": {
            "view": "extra_070",
            "region": "full",
            "psnr_gain_db": 0.4848699244338839,
            "lpips_change": -0.004159986972808838,
            "lpips_relative_improvement": 0.0065479953337570255,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "center": {
          "psnr_gain_db": 1.1495493823975718,
          "lpips_change": -0.0035877272486686818,
          "lpips_relative_improvement": 0.009038600008616358,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": true
        }
      },
      "C1_H2_vs_C0_H2": {
        "psnr_gain_db": 0.6317099381040183,
        "lpips_change": -0.007089225947856881,
        "lpips_relative_improvement": 0.015137124960946083,
        "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
        "pass": false,
        "n": 20,
        "lower_lpips": 11,
        "higher_psnr": 19,
        "worst_lpips_change": {
          "view": "extra_073",
          "region": "full",
          "psnr_gain_db": 0.29279574529256713,
          "lpips_change": 0.025233328342437744,
          "lpips_relative_improvement": -0.059165957684694896,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "best_lpips_change": {
          "view": "legacy_197",
          "region": "full",
          "psnr_gain_db": 0.8273335053597215,
          "lpips_change": -0.05375674366950989,
          "lpips_relative_improvement": 0.11815224252710943,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": true
        },
        "worst_psnr_change": {
          "view": "legacy_257",
          "region": "full",
          "psnr_gain_db": -0.03099827488017226,
          "lpips_change": 0.024939119815826416,
          "lpips_relative_improvement": -0.06062443564269213,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "roi": {
          "psnr_gain_db": 0.9885617029877114,
          "lpips_change": -0.013013526797294617,
          "lpips_relative_improvement": 0.025745853930014512,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false,
          "n": 8,
          "lower_lpips": 5,
          "higher_psnr": 8,
          "worst_lpips_change": {
            "view": "extra_078",
            "region": "两册蓝色书刊封面、细字与桌面边缘",
            "psnr_gain_db": 0.6246240135286705,
            "lpips_change": 0.02934807538986206,
            "lpips_relative_improvement": -0.08374768149010557,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_056",
            "region": "暖气片浅色纵向纹理",
            "psnr_gain_db": 3.952681268554638,
            "lpips_change": -0.07527470588684082,
            "lpips_relative_improvement": 0.15388638362002577,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": true
          },
          "worst_psnr_change": {
            "view": "extra_029",
            "region": "毛绒玩具与椅背轮廓",
            "psnr_gain_db": 0.247565703860813,
            "lpips_change": 0.00945308804512024,
            "lpips_relative_improvement": -0.024898523717309173,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "tail": {
          "views": [
            "extra_070",
            "extra_056",
            "legacy_142",
            "extra_029"
          ],
          "psnr_gain_db": 0.8104137114979508,
          "lpips_change": -0.031139470636844635,
          "lpips_relative_improvement": 0.05618843845101436,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false,
          "n": 4,
          "lower_lpips": 4,
          "higher_psnr": 4,
          "worst_lpips_change": {
            "view": "extra_070",
            "region": "full",
            "psnr_gain_db": 0.6785505780962602,
            "lpips_change": -0.005629122257232666,
            "lpips_relative_improvement": 0.00898383564054574,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_056",
            "region": "full",
            "psnr_gain_db": 1.3625658684786828,
            "lpips_change": -0.04794079065322876,
            "lpips_relative_improvement": 0.08177649887351973,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": true
          },
          "worst_psnr_change": {
            "view": "extra_029",
            "region": "full",
            "psnr_gain_db": 0.5950351599210766,
            "lpips_change": -0.04105579853057861,
            "lpips_relative_improvement": 0.081924828241433,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "center": {
          "psnr_gain_db": 0.9825885846535041,
          "lpips_change": -0.008574937283992778,
          "lpips_relative_improvement": 0.02098955486288701,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        }
      },
      "C1_H2_vs_C1_RGB": {
        "psnr_gain_db": 0.04943539856128609,
        "lpips_change": 0.008760936558246613,
        "lpips_relative_improvement": -0.019361889586772683,
        "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
        "pass": false,
        "n": 20,
        "lower_lpips": 5,
        "higher_psnr": 16,
        "worst_lpips_change": {
          "view": "legacy_427",
          "region": "full",
          "psnr_gain_db": 0.031803829603376244,
          "lpips_change": 0.025309115648269653,
          "lpips_relative_improvement": -0.054482964758936686,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "best_lpips_change": {
          "view": "extra_070",
          "region": "full",
          "psnr_gain_db": 0.1494103475946016,
          "lpips_change": -0.010192692279815674,
          "lpips_relative_improvement": 0.01614947517156899,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "worst_psnr_change": {
          "view": "extra_039",
          "region": "full",
          "psnr_gain_db": -0.8241881776324949,
          "lpips_change": -0.0023356080055236816,
          "lpips_relative_improvement": 0.006346676065070557,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "roi": {
          "psnr_gain_db": -0.04284882381962696,
          "lpips_change": -0.0015138499438762665,
          "lpips_relative_improvement": 0.0030647131014544995,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false,
          "n": 8,
          "lower_lpips": 4,
          "higher_psnr": 3,
          "worst_lpips_change": {
            "view": "extra_056",
            "region": "暖气片斜边与后方地板",
            "psnr_gain_db": -0.17622140055750357,
            "lpips_change": 0.021301448345184326,
            "lpips_relative_improvement": -0.04575894400486758,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_070",
            "region": "桌沿和显示器遮挡边界",
            "psnr_gain_db": -0.0033786334566450194,
            "lpips_change": -0.01481616497039795,
            "lpips_relative_improvement": 0.021069703598108717,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "worst_psnr_change": {
            "view": "extra_056",
            "region": "暖气片浅色纵向纹理",
            "psnr_gain_db": -0.65441508292297,
            "lpips_change": 0.00046136975288391113,
            "lpips_relative_improvement": -0.0011159788257417193,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "tail": {
          "views": [
            "extra_070",
            "extra_056",
            "legacy_312",
            "extra_085"
          ],
          "psnr_gain_db": -0.029627581946071402,
          "lpips_change": 0.012042947113513947,
          "lpips_relative_improvement": -0.023056918447785707,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false,
          "n": 4,
          "lower_lpips": 1,
          "higher_psnr": 2,
          "worst_lpips_change": {
            "view": "legacy_312",
            "region": "full",
            "psnr_gain_db": -0.030305559538145843,
            "lpips_change": 0.023627817630767822,
            "lpips_relative_improvement": -0.05016999382318124,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_070",
            "region": "full",
            "psnr_gain_db": 0.1494103475946016,
            "lpips_change": -0.010192692279815674,
            "lpips_relative_improvement": 0.01614947517156899,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "worst_psnr_change": {
            "view": "extra_056",
            "region": "full",
            "psnr_gain_db": -0.31193330641800543,
            "lpips_change": 0.01946312189102173,
            "lpips_relative_improvement": -0.03751292555831921,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "center": {
          "psnr_gain_db": -0.0074945723328898595,
          "lpips_change": 0.006612381339073159,
          "lpips_relative_improvement": -0.01681058790787295,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        }
      },
      "C1_H2_vs_C0_RGB": {
        "psnr_gain_db": 0.82791872632375,
        "lpips_change": 0.01049109995365144,
        "lpips_relative_improvement": -0.023274589248570544,
        "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
        "pass": false,
        "n": 20,
        "lower_lpips": 6,
        "higher_psnr": 20,
        "worst_lpips_change": {
          "view": "legacy_257",
          "region": "full",
          "psnr_gain_db": 0.2221564232424562,
          "lpips_change": 0.05790597200393677,
          "lpips_relative_improvement": -0.15302688923038343,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false
        },
        "best_lpips_change": {
          "view": "extra_039",
          "region": "full",
          "psnr_gain_db": 0.13589148587023203,
          "lpips_change": -0.06851989030838013,
          "lpips_relative_improvement": 0.15781113451244191,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": true
        },
        "worst_psnr_change": {
          "view": "extra_039",
          "region": "full",
          "psnr_gain_db": 0.13589148587023203,
          "lpips_change": -0.06851989030838013,
          "lpips_relative_improvement": 0.15781113451244191,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": true
        },
        "roi": {
          "psnr_gain_db": 1.2148134279999905,
          "lpips_change": -0.018387608230113983,
          "lpips_relative_improvement": 0.03599519000976808,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": true,
          "n": 8,
          "lower_lpips": 7,
          "higher_psnr": 8,
          "worst_lpips_change": {
            "view": "extra_029",
            "region": "毛绒玩具与椅背轮廓",
            "psnr_gain_db": 0.3813923776624346,
            "lpips_change": 0.03642302751541138,
            "lpips_relative_improvement": -0.10327070863931453,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          },
          "best_lpips_change": {
            "view": "extra_056",
            "region": "暖气片浅色纵向纹理",
            "psnr_gain_db": 4.078537767466937,
            "lpips_change": -0.0820830762386322,
            "lpips_relative_improvement": 0.16550140221714413,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": true
          },
          "worst_psnr_change": {
            "view": "extra_070",
            "region": "桌沿和显示器遮挡边界",
            "psnr_gain_db": 0.20085734008235612,
            "lpips_change": -0.014288187026977539,
            "lpips_relative_improvement": 0.020334146531804657,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "tail": {
          "views": [
            "extra_070",
            "extra_056",
            "extra_078",
            "extra_029"
          ],
          "psnr_gain_db": 0.9736645445358771,
          "lpips_change": -0.022083938121795654,
          "lpips_relative_improvement": 0.04088817818742434,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": false,
          "n": 4,
          "lower_lpips": 4,
          "higher_psnr": 4,
          "worst_lpips_change": {
            "view": "extra_029",
            "region": "full",
            "psnr_gain_db": 1.0002060515525493,
            "lpips_change": -0.007265746593475342,
            "lpips_relative_improvement": 0.015546697932068152,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": true
          },
          "best_lpips_change": {
            "view": "extra_056",
            "region": "full",
            "psnr_gain_db": 1.4048876725862378,
            "lpips_change": -0.03619062900543213,
            "lpips_relative_improvement": 0.06299593458145611,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": true
          },
          "worst_psnr_change": {
            "view": "extra_070",
            "region": "full",
            "psnr_gain_db": 0.6342802720284855,
            "lpips_change": -0.014352679252624512,
            "lpips_relative_improvement": 0.02259172381725996,
            "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
            "pass": false
          }
        },
        "center": {
          "psnr_gain_db": 1.142054810064682,
          "lpips_change": 0.003024654090404477,
          "lpips_relative_improvement": -0.007620043719247642,
          "threshold": "LPIPS reduction >=10% with PSNR decline <=0.2 dB, or PSNR +1 dB with LPIPS increase <=2% relative.",
          "pass": true
        }
      }
    }
  },
  "acceptance": "PARTIAL",
  "gates": {
    "psnr_db": {
      "status": "PASS",
      "threshold": 21.93,
      "operator": ">=",
      "value": 22.012560760581888
    },
    "lpips_alex": {
      "status": "PASS",
      "threshold": 0.243,
      "operator": "<=",
      "value": 0.23838761915544887
    },
    "coverage": {
      "status": "FAILED",
      "threshold": 0.99,
      "operator": ">=",
      "value": 0.9881680134315318
    },
    "own_z_p50_m": {
      "status": "PASS",
      "threshold": 0.0217,
      "operator": "<=",
      "value": 0.020526915788650513
    },
    "own_z_p90_m": {
      "status": "PASS",
      "threshold": 0.1002,
      "operator": "<=",
      "value": 0.09566460251808162
    }
  },
  "clips": [
    {
      "arm": "C0_RGB",
      "label": "照片纹理 · C0",
      "file": "media/main.mp4",
      "poster": "images/main.webp",
      "frames": 602,
      "fps": 30,
      "size": [
        1920,
        1080
      ],
      "distance_m": 1.5171121611580691,
      "audit_status": "PASS",
      "duration_s": 20.066667,
      "first_tick": 0,
      "last_tick": 2404,
      "non_support_contacts": 0,
      "supported_textured_fraction": 0.9937886452237846
    },
    {
      "arm": "C0_H2",
      "label": "高斯纹理 · C0",
      "file": "media/h2.mp4",
      "poster": "images/h2.webp",
      "frames": 602,
      "fps": 30,
      "size": [
        1920,
        1080
      ],
      "distance_m": 1.5171121611580691,
      "audit_status": "PASS",
      "duration_s": 20.066667,
      "first_tick": 0,
      "last_tick": 2404,
      "non_support_contacts": 0,
      "supported_textured_fraction": 0.9937886452237846
    },
    {
      "arm": "pair",
      "label": "照片与高斯 · 同 tick 对照",
      "file": "media/pair.mp4",
      "poster": "images/pair.webp",
      "frames": 602,
      "fps": 30,
      "size": [
        1920,
        1080
      ],
      "duration_s": 20.066667,
      "compared_arms": [
        "C0_RGB",
        "C0_H2"
      ]
    }
  ],
  "stages": [
    {
      "label": "TUM 原始照片",
      "file": "images/trace_rgb.webp",
      "detail": "训练帧 273"
    },
    {
      "label": "实测深度融合网格",
      "file": "images/trace_mesh.webp",
      "detail": "同一训练机位 · TSDF 表面法线"
    },
    {
      "label": "完整 H2 直接渲染",
      "file": "images/trace_h2.webp",
      "detail": "SH3 classic · 图集槽 081"
    },
    {
      "label": "Isaac 原生轮驱",
      "file": "images/trace_isaac.webp",
      "detail": "C0 高斯纹理 · tick 412"
    }
  ],
  "fullGaussians": 1497712,
  "modelGate": "FAILED",
  "model": {
    "weights": {
      "legacy": 0.5,
      "extra": 0.5
    },
    "psnr_db": 22.012560760581888,
    "ssim": 0.7516902026894328,
    "lpips_alex": 0.23838761915544887,
    "coverage": 0.9881680134315318,
    "own_z_p50_m": 0.020526915788650513,
    "own_z_p90_m": 0.09566460251808162
  },
  "devFrames": 182,
  "trainFrames": 362,
  "triangles": 601282,
  "trace": {
    "frame_id": 273,
    "face": 434789,
    "slot": 81,
    "native_tick": 412
  }
};
