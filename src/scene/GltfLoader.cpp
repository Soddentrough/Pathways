#include "scene/GltfLoader.hpp"
#include "core/Logger.hpp"
#include "utils/MiniJson.hpp"

#define CGLTF_IMPLEMENTATION
#include "cgltf.h"
#include "stb_image.h"

#include <algorithm>
#include <array>
#include <glm/gtc/type_ptr.hpp>
#include <filesystem>
#include <cstring>
#include <thread>
#include <atomic>

namespace pathways {

bool GltfLoader::load(const std::string& filepath, GltfScene& outScene) {
    if (!std::filesystem::exists(filepath)) {
        Logger::error("glTF file not found: {}", filepath);
        return false;
    }

    Logger::info("Loading glTF scene: {}", filepath);

    cgltf_options options{};
    cgltf_data* data = nullptr;
    cgltf_result result = cgltf_parse_file(&options, filepath.c_str(), &data);
    if (result != cgltf_result_success) {
        Logger::error("Failed to parse glTF file: {} (code: {})", filepath, (int)result);
        return false;
    }

    result = cgltf_load_buffers(&options, data, filepath.c_str());
    if (result != cgltf_result_success) {
        Logger::error("Failed to load glTF buffers: {} (code: {})", filepath, (int)result);
        cgltf_free(data);
        return false;
    }

    outScene.assetName = std::filesystem::path(filepath).stem().string();

    // Track used and required extensions
    for (size_t i = 0; i < data->extensions_used_count; ++i) {
        if (data->extensions_used[i]) {
            outScene.extensionsUsed.emplace_back(data->extensions_used[i]);
            if (std::strcmp(data->extensions_used[i], "KHR_mesh_quantization") == 0) {
                outScene.hasMeshQuantization = true;
            }
        }
    }
    for (size_t i = 0; i < data->extensions_required_count; ++i) {
        if (data->extensions_required[i]) {
            outScene.extensionsRequired.emplace_back(data->extensions_required[i]);
            if (std::strcmp(data->extensions_required[i], "KHR_mesh_quantization") == 0) {
                outScene.hasMeshQuantization = true;
            }
        }
    }
    if (outScene.hasMeshQuantization) {
        Logger::info("glTF: KHR_mesh_quantization extension detected and enabled for '{}'", outScene.assetName);
    }

    // Determine sRGB status for textures (baseColor and emissive textures are sRGB in glTF 2.0)
    std::vector<bool> textureIsSrgb(data->textures_count, false);
    for (size_t i = 0; i < data->materials_count; ++i) {
        const auto& mat = data->materials[i];
        if (mat.has_pbr_metallic_roughness && mat.pbr_metallic_roughness.base_color_texture.texture) {
            size_t idx = cgltf_texture_index(data, mat.pbr_metallic_roughness.base_color_texture.texture);
            if (idx < textureIsSrgb.size()) textureIsSrgb[idx] = true;
        }
        if (mat.has_pbr_specular_glossiness && mat.pbr_specular_glossiness.diffuse_texture.texture) {
            size_t idx = cgltf_texture_index(data, mat.pbr_specular_glossiness.diffuse_texture.texture);
            if (idx < textureIsSrgb.size()) textureIsSrgb[idx] = true;
        }
        if (mat.emissive_texture.texture) {
            size_t idx = cgltf_texture_index(data, mat.emissive_texture.texture);
            if (idx < textureIsSrgb.size()) textureIsSrgb[idx] = true;
        }
        if (mat.has_specular && mat.specular.specular_color_texture.texture) {
            size_t idx = cgltf_texture_index(data, mat.specular.specular_color_texture.texture);
            if (idx < textureIsSrgb.size()) textureIsSrgb[idx] = true;
        }
    }

    // 0. Parse Images and Textures in parallel across CPU worker threads
    std::filesystem::path sceneDir = std::filesystem::path(filepath).parent_path();
    outScene.textures.resize(data->textures_count);

    auto loadTextureWorker = [&](size_t t) {
        const auto& tex = data->textures[t];
        TextureData texData{};
        texData.isSrgb = (t < textureIsSrgb.size()) ? textureIsSrgb[t] : false;
        if (tex.image) {
            int w = 0, h = 0, comp = 0;
            stbi_uc* rawPixels = nullptr;
            if (tex.image->buffer_view) {
                const uint8_t* bufPtr = cgltf_buffer_view_data(tex.image->buffer_view);
                if (bufPtr) {
                    rawPixels = stbi_load_from_memory(bufPtr, static_cast<int>(tex.image->buffer_view->size), &w, &h, &comp, 4);
                }
            } else if (tex.image->uri) {
                std::filesystem::path imagePath = sceneDir / tex.image->uri;
                rawPixels = stbi_load(imagePath.string().c_str(), &w, &h, &comp, 4);
            }

            if (rawPixels && w > 0 && h > 0) {
                texData.width = static_cast<uint32_t>(w);
                texData.height = static_cast<uint32_t>(h);
                const size_t pixelCount = static_cast<size_t>(w) * static_cast<size_t>(h);
                uint8_t minA = 255, maxA = 0, maxR = 0, minB = 255, maxB = 0;
                size_t passHalfCount = 0;
                for (size_t p = 0; p < pixelCount; ++p) {
                    const uint8_t r = rawPixels[p * 4 + 0];
                    const uint8_t b = rawPixels[p * 4 + 2];
                    const uint8_t a = rawPixels[p * 4 + 3];
                    if (r > maxR) maxR = r;
                    if (b < minB) minB = b;
                    if (b > maxB) maxB = b;
                    if (a < minA) minA = a;
                    if (a > maxA) maxA = a;
                    if (a >= 128u) ++passHalfCount;
                }
                texData.minAlpha = (comp >= 4) ? minA : 255;
                texData.maxAlpha = (comp >= 4) ? maxA : 255;
                texData.alphaCoverage = (comp >= 4 && pixelCount > 0)
                    ? static_cast<float>(static_cast<double>(passHalfCount) / static_cast<double>(pixelCount))
                    : 1.0f;
                texData.maxRed = maxR;
                texData.minBlue = minB;
                texData.maxBlue = maxB;
                texData.pixels.assign(rawPixels, rawPixels + (pixelCount * 4));
                stbi_image_free(rawPixels);
            }
        }
        outScene.textures[t] = std::move(texData);
    };

    uint32_t numWorkers = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    if (data->textures_count <= 1 || numWorkers <= 1) {
        for (size_t t = 0; t < data->textures_count; ++t) {
            loadTextureWorker(t);
        }
    } else {
        uint32_t threadCount = std::min<uint32_t>(numWorkers, static_cast<uint32_t>(data->textures_count));
        std::vector<std::thread> workers;
        workers.reserve(threadCount);
        std::atomic<size_t> nextIndex{0};
        for (uint32_t id = 0; id < threadCount; ++id) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t t = nextIndex.fetch_add(1, std::memory_order_relaxed);
                    if (t >= data->textures_count) break;
                    loadTextureWorker(t);
                }
            });
        }
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    // 1. Parse Materials
    for (size_t i = 0; i < data->materials_count; ++i) {
        const auto& mat = data->materials[i];
        MaterialGPU gpuMat{};
        gpuMat.albedo = glm::vec4(1.0f);
        gpuMat.emissive = glm::vec4(0.0f);
        gpuMat.roughness = 1.0f;
        gpuMat.metallic = 0.0f;
        gpuMat.ior = 1.5f;
        gpuMat.transmission = 0.0f;
        gpuMat.type = MATERIAL_DIFFUSE;
        gpuMat.albedoTex = 0;
        gpuMat.normalTex = 0;
        gpuMat.mrTex = 0;
        gpuMat.emissiveTex = 0;
        gpuMat.occlusionTex = 0;
        gpuMat.transmissionTex = 0;
        gpuMat.alphaCutoff = mat.alpha_cutoff > 0.0f ? mat.alpha_cutoff : 0.5f;
        gpuMat.alphaMode = static_cast<uint32_t>(mat.alpha_mode);
        gpuMat.occlusionStrength = 1.0f;
        gpuMat.normalScale = 1.0f;
        gpuMat.thicknessTex = 0;

        if (mat.has_pbr_metallic_roughness) {
            const auto& pbr = mat.pbr_metallic_roughness;
            gpuMat.albedo = glm::make_vec4(pbr.base_color_factor);
            gpuMat.metallic = pbr.metallic_factor;
            gpuMat.roughness = pbr.roughness_factor;
            if (pbr.base_color_texture.texture) {
                gpuMat.albedoTex = static_cast<uint32_t>(cgltf_texture_index(data, pbr.base_color_texture.texture)) + 1;
            }
            if (pbr.metallic_roughness_texture.texture) {
                gpuMat.mrTex = static_cast<uint32_t>(cgltf_texture_index(data, pbr.metallic_roughness_texture.texture)) + 1;
            }
            if (gpuMat.mrTex == 0u && gpuMat.metallic >= 0.99f) {
                gpuMat.type = MATERIAL_METALLIC;
            }
        } else if (mat.has_pbr_specular_glossiness) {
            const auto& pbr = mat.pbr_specular_glossiness;
            gpuMat.albedo = glm::make_vec4(pbr.diffuse_factor);
            gpuMat.roughness = 1.0f - pbr.glossiness_factor;
            float specLum = 0.299f * pbr.specular_factor[0] + 0.587f * pbr.specular_factor[1] + 0.114f * pbr.specular_factor[2];
            gpuMat.metallic = specLum;
            if (pbr.diffuse_texture.texture) {
                gpuMat.albedoTex = static_cast<uint32_t>(cgltf_texture_index(data, pbr.diffuse_texture.texture)) + 1;
            }
            if (gpuMat.metallic >= 0.99f) {
                gpuMat.type = MATERIAL_METALLIC;
            }
        }

        if (mat.normal_texture.texture) {
            gpuMat.normalTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.normal_texture.texture)) + 1;
            if (mat.normal_texture.scale != 0.0f) {
                gpuMat.normalScale = mat.normal_texture.scale;
            }
        }

        if (mat.occlusion_texture.texture) {
            gpuMat.occlusionTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.occlusion_texture.texture)) + 1;
            if (mat.occlusion_texture.scale != 0.0f) {
                gpuMat.occlusionStrength = mat.occlusion_texture.scale;
            }
        }

        if (mat.emissive_texture.texture) {
            gpuMat.emissiveTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.emissive_texture.texture)) + 1;
        }

        if (mat.has_ior) {
            gpuMat.ior = mat.ior.ior;
        }

        if (mat.has_transmission) {
            gpuMat.transmission = mat.transmission.transmission_factor;
            if (mat.transmission.transmission_texture.texture) {
                gpuMat.transmissionTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.transmission.transmission_texture.texture)) + 1;
            }
            if (gpuMat.transmission > 0.05f) {
                gpuMat.type = MATERIAL_DIELECTRIC;
            }
        }

        // Check PBRT extras if available from scene conversion
        if (mat.extras.data && mat.extras.data[0] != '\0') {
            std::string_view extrasStr(mat.extras.data);
            if (extrasStr.find("\"dielectric\"") != std::string_view::npos ||
                extrasStr.find("\"glass\"") != std::string_view::npos) {
                gpuMat.type = MATERIAL_DIELECTRIC;
                gpuMat.transmission = 1.0f;
                if (gpuMat.ior < 1.05f) gpuMat.ior = 1.5f;
            } else if (extrasStr.find("\"conductor\"") != std::string_view::npos) {
                gpuMat.type = MATERIAL_METALLIC;
                gpuMat.metallic = 1.0f;
            } else if (extrasStr.find("\"coateddiffuse\"") != std::string_view::npos) {
                gpuMat.clearcoat = 1.0f;
            }
        }

        if (mat.has_emissive_strength) {
            float strength = mat.emissive_strength.emissive_strength;
            gpuMat.emissive = glm::vec4(
                mat.emissive_factor[0] * strength,
                mat.emissive_factor[1] * strength,
                mat.emissive_factor[2] * strength,
                1.0f
            );
        } else {
            gpuMat.emissive = glm::vec4(
                mat.emissive_factor[0],
                mat.emissive_factor[1],
                mat.emissive_factor[2],
                1.0f
            );
        }

        if (mat.has_clearcoat) {
            gpuMat.clearcoat = mat.clearcoat.clearcoat_factor;
            gpuMat.clearcoatRoughness = mat.clearcoat.clearcoat_roughness_factor;
            if (mat.clearcoat.clearcoat_texture.texture) {
                gpuMat.clearcoatTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.clearcoat.clearcoat_texture.texture)) + 1;
            }
            if (mat.clearcoat.clearcoat_roughness_texture.texture) {
                gpuMat.clearcoatRoughnessTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.clearcoat.clearcoat_roughness_texture.texture)) + 1;
            }
            if (mat.clearcoat.clearcoat_normal_texture.texture) {
                gpuMat.clearcoatNormalTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.clearcoat.clearcoat_normal_texture.texture)) + 1;
            }
        }

        if (mat.has_volume) {
            gpuMat.thickness = mat.volume.thickness_factor;
            gpuMat.attenuationColor = glm::vec4(
                mat.volume.attenuation_color[0],
                mat.volume.attenuation_color[1],
                mat.volume.attenuation_color[2],
                mat.volume.attenuation_distance
            );
            if (mat.volume.thickness_texture.texture) {
                gpuMat.thicknessTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.volume.thickness_texture.texture)) + 1;
            }
        } else if (gpuMat.type == MATERIAL_DIELECTRIC || gpuMat.transmission > 0.05f) {
            // Check if material has explicit PBRT extras indicating solid volumetric dielectric
            bool isPbrtVolumetric = false;
            if (mat.extras.data && mat.extras.data[0] != '\0') {
                std::string_view extrasStr(mat.extras.data);
                if (extrasStr.find("\"dielectric\"") != std::string_view::npos ||
                    extrasStr.find("\"glass\"") != std::string_view::npos) {
                    isPbrtVolumetric = true;
                }
            }
            if (isPbrtVolumetric) {
                gpuMat.thickness = 1.0f; // PBRT volumetric dielectric
            } else {
                // glTF 2.0 specification: KHR_materials_transmission without KHR_materials_volume is strictly thin-walled
                gpuMat.thickness = 0.0f;
            }
        }

        if (mat.has_specular) {
            float specColorMax = std::max({
                mat.specular.specular_color_factor[0],
                mat.specular.specular_color_factor[1],
                mat.specular.specular_color_factor[2]
            });
            gpuMat.specularFactor = mat.specular.specular_factor * std::clamp(specColorMax, 0.0f, 2.0f);
            if (mat.specular.specular_texture.texture) {
                gpuMat.specularTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.specular.specular_texture.texture)) + 1;
            }
        }

        // Canonicalize Lumberyard / FBX-to-glTF ORM maps mis-exported into KHR_materials_specular:
        // Lumberyard Bistro packs Roughness in G, Metallic in B, R = 0, and Alpha = 255 inside *_Specular.png,
        // leaving metallicRoughnessTexture unbound with roughnessFactor = 0.5.
        if (gpuMat.mrTex == 0 && gpuMat.specularTex > 0 &&
            gpuMat.specularTex <= outScene.textures.size() &&
            gpuMat.transmission <= 0.05f && gpuMat.type != MATERIAL_DIELECTRIC) {
            const auto& specTex = outScene.textures[gpuMat.specularTex - 1];
            if (!specTex.pixels.empty() && specTex.minAlpha == 255 && specTex.maxRed == 0) {
                gpuMat.mrTex = gpuMat.specularTex;
                gpuMat.specularTex = 0;
                gpuMat.roughness = 1.0f;
                if (specTex.maxBlue == 0) {
                    gpuMat.metallic = 0.0f;
                    gpuMat.type = MATERIAL_DIFFUSE;
                } else if (specTex.minBlue >= 128) {
                    gpuMat.metallic = 1.0f;
                    gpuMat.type = MATERIAL_METALLIC;
                } else {
                    gpuMat.metallic = 1.0f;
                    gpuMat.type = MATERIAL_DIFFUSE;
                }
            }
        }

        // Canonicalize ALPHA_MODE_MASK / ALPHA_MODE_BLEND materials whose effective alpha is 100% opaque
        // (e.g. 58/62 BLEND materials in bistro_interior.glb and 120/132 in bistro_exterior.glb have alpha == 255 everywhere).
        if (gpuMat.alphaMode != ALPHA_MODE_OPAQUE) {
            float texMinAlpha = 1.0f;
            if (gpuMat.albedoTex > 0 && gpuMat.albedoTex <= outScene.textures.size()) {
                const auto& albTex = outScene.textures[gpuMat.albedoTex - 1];
                if (!albTex.pixels.empty()) {
                    texMinAlpha = static_cast<float>(albTex.minAlpha) * (1.0f / 255.0f);
                }
            }
            const float minEffAlpha = gpuMat.albedo.a * texMinAlpha;
            if ((gpuMat.alphaMode == ALPHA_MODE_MASK && minEffAlpha >= gpuMat.alphaCutoff) ||
                (gpuMat.alphaMode == ALPHA_MODE_BLEND && minEffAlpha >= (254.5f / 255.0f))) {
                gpuMat.alphaMode = ALPHA_MODE_OPAQUE;
            }
        }

        if (mat.has_anisotropy) {
            gpuMat.anisotropyStrength = mat.anisotropy.anisotropy_strength;
            gpuMat.anisotropyRotation = mat.anisotropy.anisotropy_rotation;
            if (mat.anisotropy.anisotropy_texture.texture) {
                gpuMat.anisotropyTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.anisotropy.anisotropy_texture.texture)) + 1;
            }
        }

        if (mat.has_dispersion) {
            gpuMat.dispersion = mat.dispersion.dispersion;
        }

        if (mat.has_sheen) {
            gpuMat.sheenColor = glm::vec3(
                mat.sheen.sheen_color_factor[0],
                mat.sheen.sheen_color_factor[1],
                mat.sheen.sheen_color_factor[2]
            );
            gpuMat.sheenRoughness = mat.sheen.sheen_roughness_factor;
            if (mat.sheen.sheen_color_texture.texture) {
                gpuMat.sheenTex = static_cast<uint32_t>(cgltf_texture_index(data, mat.sheen.sheen_color_texture.texture)) + 1;
            }
        }

        if (mat.has_iridescence) {
            gpuMat.iridescence = mat.iridescence.iridescence_factor;
            gpuMat.iridescenceIor = mat.iridescence.iridescence_ior;
            gpuMat.iridescenceThickness = mat.iridescence.iridescence_thickness_max;
        }

        bool hasTextures = (gpuMat.albedoTex > 0 || gpuMat.mrTex > 0 || gpuMat.normalTex > 0 ||
                            gpuMat.occlusionTex > 0 || gpuMat.emissiveTex > 0 || gpuMat.transmissionTex > 0 ||
                            gpuMat.clearcoatTex > 0 || gpuMat.clearcoatRoughnessTex > 0 || gpuMat.clearcoatNormalTex > 0 ||
                            gpuMat.thicknessTex > 0 || gpuMat.specularTex > 0 ||
                            gpuMat.anisotropyTex > 0 || gpuMat.sheenTex > 0);
        if (!hasTextures && (gpuMat.emissive.r > 0.1f || gpuMat.emissive.g > 0.1f || gpuMat.emissive.b > 0.1f)) {
            gpuMat.type = MATERIAL_EMISSIVE;
        }

        outScene.materials.push_back(gpuMat);
    }

    if (outScene.materials.empty()) {
        // Default white diffuse material
        MaterialGPU defMat{};
        defMat.albedo = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
        defMat.roughness = 0.8f;
        defMat.metallic = 0.0f;
        defMat.type = MATERIAL_DIFFUSE;
        outScene.materials.push_back(defMat);
    }

    // 2. Parse Meshes in parallel across CPU worker threads
    outScene.meshes.resize(data->meshes_count);
    auto parseMeshWorker = [&](size_t m) {
        const auto& mesh = data->meshes[m];
        GltfMesh outMesh;
        outMesh.name = mesh.name ? mesh.name : ("Mesh_" + std::to_string(m));

        for (size_t p = 0; p < mesh.primitives_count; ++p) {
            const auto& prim = mesh.primitives[p];
            if (prim.type != cgltf_primitive_type_triangles) continue;

            GltfMeshPrimitive outPrim;
            if (prim.material) {
                outPrim.materialIndex = static_cast<uint32_t>(prim.material - data->materials);
            } else {
                outPrim.materialIndex = 0;
            }

            const cgltf_accessor* posAccessor = nullptr;
            const cgltf_accessor* normAccessor = nullptr;
            const cgltf_accessor* texAccessor = nullptr;
            const cgltf_accessor* tanAccessor = nullptr;

            for (size_t a = 0; a < prim.attributes_count; ++a) {
                const auto& attr = prim.attributes[a];
                if (attr.type == cgltf_attribute_type_position) posAccessor = attr.data;
                else if (attr.type == cgltf_attribute_type_normal) normAccessor = attr.data;
                else if (attr.type == cgltf_attribute_type_texcoord && attr.index == 0) texAccessor = attr.data;
                else if (attr.type == cgltf_attribute_type_tangent) tanAccessor = attr.data;
            }

            if (!posAccessor) continue;

            size_t vertexCount = posAccessor->count;
            outPrim.vertices.resize(vertexCount);

            // Batch unpack positions
            std::vector<float> posData(vertexCount * 3);
            cgltf_accessor_unpack_floats(posAccessor, posData.data(), posData.size());
            if (posAccessor->normalized) {
                if (posAccessor->component_type == cgltf_component_type_r_8 || posAccessor->component_type == cgltf_component_type_r_16) {
                    for (float& pVal : posData) {
                        pVal = std::clamp(pVal, -1.0f, 1.0f);
                    }
                } else {
                    for (float& pVal : posData) {
                        pVal = std::clamp(pVal, 0.0f, 1.0f);
                    }
                }
            }

            // Batch unpack normals
            std::vector<float> normData;
            if (normAccessor) {
                normData.resize(vertexCount * 3);
                cgltf_accessor_unpack_floats(normAccessor, normData.data(), normData.size());
                if (normAccessor->normalized) {
                    for (float& n : normData) {
                        n = std::clamp(n, -1.0f, 1.0f);
                    }
                }
            }

            // Batch unpack texture coordinates
            std::vector<float> texData;
            if (texAccessor) {
                texData.resize(vertexCount * 2);
                cgltf_accessor_unpack_floats(texAccessor, texData.data(), texData.size());
                if (texAccessor->normalized) {
                    if (texAccessor->component_type == cgltf_component_type_r_8 || texAccessor->component_type == cgltf_component_type_r_16) {
                        for (float& t : texData) {
                            t = std::clamp(t, -1.0f, 1.0f);
                        }
                    } else {
                        for (float& t : texData) {
                            t = std::clamp(t, 0.0f, 1.0f);
                        }
                    }
                }

                // Dequantize unnormalized texture coordinates if KHR_texture_transform is present on primitive material
                const cgltf_texture_view* transformTexView = nullptr;
                if (prim.material) {
                    if (prim.material->has_pbr_metallic_roughness && prim.material->pbr_metallic_roughness.base_color_texture.has_transform) {
                        transformTexView = &prim.material->pbr_metallic_roughness.base_color_texture;
                    } else if (prim.material->has_pbr_specular_glossiness && prim.material->pbr_specular_glossiness.diffuse_texture.has_transform) {
                        transformTexView = &prim.material->pbr_specular_glossiness.diffuse_texture;
                    } else if (prim.material->normal_texture.has_transform) {
                        transformTexView = &prim.material->normal_texture;
                    } else if (prim.material->emissive_texture.has_transform) {
                        transformTexView = &prim.material->emissive_texture;
                    }
                }

                if (transformTexView) {
                    float sx = transformTexView->transform.scale[0];
                    float sy = transformTexView->transform.scale[1];
                    float ox = transformTexView->transform.offset[0];
                    float oy = transformTexView->transform.offset[1];
                    float r = transformTexView->transform.rotation;
                    float cosR = std::cos(r);
                    float sinR = std::sin(r);
                    for (size_t v = 0; v < vertexCount; ++v) {
                        float u = texData[v * 2 + 0];
                        float w_v = texData[v * 2 + 1];
                        texData[v * 2 + 0] = u * cosR * sx - w_v * sinR * sy + ox;
                        texData[v * 2 + 1] = u * sinR * sx + w_v * cosR * sy + oy;
                    }
                }
            }

            // Batch unpack tangents
            std::vector<float> tanData;
            if (tanAccessor) {
                tanData.resize(vertexCount * 4);
                cgltf_accessor_unpack_floats(tanAccessor, tanData.data(), tanData.size());
                if (tanAccessor->normalized) {
                    for (float& t : tanData) {
                        t = std::clamp(t, -1.0f, 1.0f);
                    }
                }
            }

            for (size_t v = 0; v < vertexCount; ++v) {
                float u = texAccessor ? texData[v * 2 + 0] : 0.0f;
                float w_v = texAccessor ? texData[v * 2 + 1] : 0.0f;

                outPrim.vertices[v].position = glm::vec4(
                    posData[v * 3 + 0],
                    posData[v * 3 + 1],
                    posData[v * 3 + 2],
                    u
                );

                if (normAccessor) {
                    glm::vec3 n(normData[v * 3 + 0], normData[v * 3 + 1], normData[v * 3 + 2]);
                    float len2 = glm::dot(n, n);
                    if (len2 > 1e-10f) {
                        n /= std::sqrt(len2);
                    } else {
                        n = glm::vec3(0.0f, 1.0f, 0.0f);
                    }
                    outPrim.vertices[v].normal = glm::vec4(n, w_v);
                } else {
                    outPrim.vertices[v].normal = glm::vec4(0.0f, 0.0f, 0.0f, w_v);
                }

                if (tanAccessor) {
                    glm::vec3 t(tanData[v * 4 + 0], tanData[v * 4 + 1], tanData[v * 4 + 2]);
                    float len2 = glm::dot(t, t);
                    if (len2 > 1e-10f) {
                        t /= std::sqrt(len2);
                    } else {
                        t = glm::vec3(1.0f, 0.0f, 0.0f);
                    }
                    float sign = (tanData[v * 4 + 3] < 0.0f) ? -1.0f : 1.0f;
                    outPrim.vertices[v].tangent = glm::vec4(t, sign);
                } else {
                    outPrim.vertices[v].tangent = glm::vec4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }

            // Indices
            if (prim.indices) {
                outPrim.indices.resize(prim.indices->count);
                cgltf_accessor_unpack_indices(prim.indices, outPrim.indices.data(), sizeof(uint32_t), prim.indices->count);
            } else {
                outPrim.indices.resize(vertexCount);
                for (size_t idx = 0; idx < vertexCount; ++idx) {
                    outPrim.indices[idx] = static_cast<uint32_t>(idx);
                }
            }

            outMesh.primitives.push_back(std::move(outPrim));
        }

        outScene.meshes[m] = std::move(outMesh);
    };

    if (data->meshes_count <= 1 || numWorkers <= 1) {
        for (size_t m = 0; m < data->meshes_count; ++m) {
            parseMeshWorker(m);
        }
    } else {
        uint32_t meshThreadCount = std::min<uint32_t>(numWorkers, static_cast<uint32_t>(data->meshes_count));
        std::vector<std::thread> meshWorkers;
        meshWorkers.reserve(meshThreadCount);
        std::atomic<size_t> nextMesh{0};
        for (uint32_t id = 0; id < meshThreadCount; ++id) {
            meshWorkers.emplace_back([&]() {
                while (true) {
                    size_t m = nextMesh.fetch_add(1, std::memory_order_relaxed);
                    if (m >= data->meshes_count) break;
                    parseMeshWorker(m);
                }
            });
        }
        for (auto& w : meshWorkers) {
            if (w.joinable()) w.join();
        }
    }

    // 3. Parse Nodes & Hierarchy
    for (size_t n = 0; n < data->nodes_count; ++n) {
        const auto& node = data->nodes[n];
        GltfNode outNode;
        outNode.name = node.name ? node.name : ("Node_" + std::to_string(n));

        if (node.mesh) {
            outNode.meshIndex = static_cast<int32_t>(node.mesh - data->meshes);
        }

        float worldMat[16];
        cgltf_node_transform_world(&node, worldMat);
        outNode.worldTransform = glm::make_mat4(worldMat);

        for (size_t c = 0; c < node.children_count; ++c) {
            outNode.children.push_back(static_cast<uint32_t>(node.children[c] - data->nodes));
        }

        outScene.nodes.push_back(std::move(outNode));
    }

    // 4. Parse Punctual Lights (KHR_lights_punctual)
    for (size_t n = 0; n < data->nodes_count; ++n) {
        const auto& node = data->nodes[n];
        if (node.light) {
            const auto& light = *node.light;
            float worldMat[16];
            cgltf_node_transform_world(&node, worldMat);
            glm::mat4 M = glm::make_mat4(worldMat);
            glm::vec3 pos = glm::vec3(M[3]);

            LightGPU gpuLight{};
            gpuLight.emission = glm::vec4(
                light.color[0] * light.intensity,
                light.color[1] * light.intensity,
                light.color[2] * light.intensity,
                1.0f
            );

            if (light.type == cgltf_light_type_spot) {
                gpuLight.position = glm::vec4(pos, LIGHT_SPOT);
                glm::vec3 dir = -glm::normalize(glm::vec3(M[2]));
                gpuLight.normal = glm::vec4(dir, 0.0f);
                gpuLight.u.w = std::cos(light.spot_inner_cone_angle);
                gpuLight.v.w = std::cos(light.spot_outer_cone_angle);
            } else if (light.type == cgltf_light_type_directional) {
                // glTF directional light illuminates along -Z.
                // NEE shadow rays sample toward the light (+Z).
                glm::vec3 dirToLight = glm::normalize(glm::vec3(M[2]));
                gpuLight.position = glm::vec4(pos, LIGHT_DIRECTIONAL);
                gpuLight.normal = glm::vec4(dirToLight, 0.0f);
            } else {
                // Point light proxy: small quad of radius 0.05m
                const float r = 0.05f;
                gpuLight.position = glm::vec4(pos - glm::vec3(r * 0.5f, r * 0.5f, 0.0f), LIGHT_AREA_QUAD);
                gpuLight.u = glm::vec4(r, 0.0f, 0.0f, 0.0f);
                gpuLight.v = glm::vec4(0.0f, r, 0.0f, 0.0f);
                gpuLight.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
                gpuLight.emission.w = r * r;
            }

            outScene.lights.push_back(gpuLight);
        }
    }

    // Fallback: If lights were defined at the document root without node instantiation
    if (outScene.lights.empty() && data->lights_count > 0) {
        for (size_t l = 0; l < data->lights_count; ++l) {
            const auto& light = data->lights[l];
            LightGPU gpuLight{};
            gpuLight.emission = glm::vec4(
                light.color[0] * light.intensity,
                light.color[1] * light.intensity,
                light.color[2] * light.intensity,
                1.0f
            );
            if (light.type == cgltf_light_type_directional) {
                gpuLight.position = glm::vec4(0.0f, 0.0f, 0.0f, LIGHT_DIRECTIONAL);
                gpuLight.normal = glm::vec4(0.0f, 1.0f, 0.0f, 0.0f);
            } else if (light.type == cgltf_light_type_spot) {
                gpuLight.position = glm::vec4(0.0f, 0.0f, 0.0f, LIGHT_SPOT);
                gpuLight.normal = glm::vec4(0.0f, -1.0f, 0.0f, 0.0f);
                gpuLight.u.w = std::cos(light.spot_inner_cone_angle);
                gpuLight.v.w = std::cos(light.spot_outer_cone_angle);
            } else {
                const float r = 0.05f;
                gpuLight.position = glm::vec4(-r * 0.5f, -r * 0.5f, 0.0f, LIGHT_AREA_QUAD);
                gpuLight.u = glm::vec4(r, 0.0f, 0.0f, 0.0f);
                gpuLight.v = glm::vec4(0.0f, r, 0.0f, 0.0f);
                gpuLight.normal = glm::vec4(0.0f, 0.0f, 1.0f, 0.0f);
                gpuLight.emission.w = r * r;
            }
            outScene.lights.push_back(gpuLight);
        }
    }

    // 4b. Parse scene authoring metadata and metadata lights (e.g. from PBRT / USD conversion)
    const char* extrasJson = nullptr;
    if (data->extras.data && data->extras.data[0] != '\0') {
        extrasJson = data->extras.data;
    } else if (data->asset.extras.data && data->asset.extras.data[0] != '\0') {
        extrasJson = data->asset.extras.data;
    } else if (data->scene && data->scene->extras.data && data->scene->extras.data[0] != '\0') {
        extrasJson = data->scene->extras.data;
    }

    if (extrasJson) {
        MiniJsonParser jsonParser(extrasJson);
        JsonVal root = jsonParser.parseVal();
        if (root.is_object()) {
            if (root.contains("sourceFormat")) {
                outScene.sceneSourceFormat = root["sourceFormat"].as_string();
                outScene.hasSceneMetadata = true;
            } else if (root.contains("format")) {
                outScene.sceneSourceFormat = root["format"].as_string();
                outScene.hasSceneMetadata = true;
            }

            // Ingest render settings (PBRT or direct render object)
            JsonVal renderVal;
            if (root.contains("pbrt") && root["pbrt"].is_object() && root["pbrt"].contains("render")) {
                renderVal = root["pbrt"]["render"];
            } else if (root.contains("render")) {
                renderVal = root["render"];
            }

            if (renderVal.is_object()) {
                outScene.hasSceneMetadata = true;
                if (renderVal.contains("samples_per_pixel")) {
                    outScene.sceneDefaultSpp = renderVal["samples_per_pixel"].as_uint();
                } else if (renderVal.contains("spp")) {
                    outScene.sceneDefaultSpp = renderVal["spp"].as_uint();
                }

                if (renderVal.contains("max_depth")) {
                    outScene.sceneDefaultMaxBounces = renderVal["max_depth"].as_uint();
                } else if (renderVal.contains("max_bounces")) {
                    outScene.sceneDefaultMaxBounces = renderVal["max_bounces"].as_uint();
                }

                if (renderVal.contains("resolution") && renderVal["resolution"].is_array() && renderVal["resolution"].arr.size() >= 2) {
                    outScene.sceneDefaultWidth = renderVal["resolution"][0].as_uint();
                    outScene.sceneDefaultHeight = renderVal["resolution"][1].as_uint();
                }
            }

            // Ingest metadata light sources if glTF punctual lights were omitted by the exporter
            JsonVal lightsVal;
            if (root.contains("pbrt") && root["pbrt"].is_object() && root["pbrt"].contains("light_sources")) {
                lightsVal = root["pbrt"]["light_sources"];
            } else if (root.contains("light_sources")) {
                lightsVal = root["light_sources"];
            } else if (root.contains("light_mappings")) {
                lightsVal = root["light_mappings"];
            }

            if (lightsVal.is_array() && outScene.lights.empty()) {
                for (const auto& lEntry : lightsVal.arr) {
                    if (!lEntry.is_object()) continue;

                    std::string lightType = lEntry.contains("pbrt") ? lEntry["pbrt"].as_string() : (lEntry.contains("type") ? lEntry["type"].as_string() : "");
                    if (lightType == "distant") {
                        glm::vec3 from(0.0f);
                        glm::vec3 to(0.0f);
                        bool hasFromTo = false;

                        if (lEntry.contains("from") && lEntry["from"].is_array() && lEntry["from"].arr.size() >= 3 &&
                            lEntry.contains("to") && lEntry["to"].is_array() && lEntry["to"].arr.size() >= 3) {
                            from = glm::vec3(
                                lEntry["from"][0].as_float(),
                                lEntry["from"][1].as_float(),
                                lEntry["from"][2].as_float()
                            );
                            to = glm::vec3(
                                lEntry["to"][0].as_float(),
                                lEntry["to"][1].as_float(),
                                lEntry["to"][2].as_float()
                            );
                            hasFromTo = true;
                        }

                        glm::vec3 dirToLight(0.0f, 1.0f, 0.0f);
                        if (hasFromTo) {
                            glm::vec3 d = from - to;
                            if (glm::length(d) > 1e-4f) {
                                dirToLight = glm::normalize(d);
                            }
                        } else if (lEntry.contains("dir_to_light") && lEntry["dir_to_light"].is_array() && lEntry["dir_to_light"].arr.size() >= 3) {
                            dirToLight = glm::normalize(glm::vec3(
                                lEntry["dir_to_light"][0].as_float(),
                                lEntry["dir_to_light"][1].as_float(),
                                lEntry["dir_to_light"][2].as_float()
                            ));
                        }

                        glm::vec3 radiance(10.0f);
                        if (lEntry.contains("radiance_rgb") && lEntry["radiance_rgb"].is_array() && lEntry["radiance_rgb"].arr.size() >= 3) {
                            radiance = glm::vec3(
                                lEntry["radiance_rgb"][0].as_float(10.0f),
                                lEntry["radiance_rgb"][1].as_float(10.0f),
                                lEntry["radiance_rgb"][2].as_float(10.0f)
                            );
                        } else if (lEntry.contains("color") && lEntry["color"].is_array() && lEntry["color"].arr.size() >= 3) {
                            float intensity = lEntry.contains("intensity") ? lEntry["intensity"].as_float(1.0f) : 1.0f;
                            radiance = glm::vec3(
                                lEntry["color"][0].as_float(1.0f),
                                lEntry["color"][1].as_float(1.0f),
                                lEntry["color"][2].as_float(1.0f)
                            ) * intensity;
                        }

                        LightGPU gpuLight{};
                        gpuLight.position = glm::vec4(0.0f, 0.0f, 0.0f, LIGHT_DIRECTIONAL);
                        gpuLight.normal = glm::vec4(dirToLight, 0.0f);
                        gpuLight.emission = glm::vec4(radiance, 1.0f);
                        outScene.lights.push_back(gpuLight);

                        Logger::info("GltfLoader: Ingested authoring distant sun from {} metadata: dir=({:.3f},{:.3f},{:.3f}), radiance=({:.1f},{:.1f},{:.1f})",
                                     outScene.sceneSourceFormat.empty() ? "scene" : outScene.sceneSourceFormat.c_str(),
                                     dirToLight.x, dirToLight.y, dirToLight.z,
                                     radiance.r, radiance.g, radiance.b);
                    }
                }
            }

            if (outScene.hasSceneMetadata) {
                Logger::info("GltfLoader: Scene metadata found - Format: {}, Default SPP: {}, Max Bounces: {}, Target Res: {}x{}",
                             outScene.sceneSourceFormat.empty() ? "Unknown" : outScene.sceneSourceFormat.c_str(),
                             outScene.sceneDefaultSpp,
                             outScene.sceneDefaultMaxBounces,
                             outScene.sceneDefaultWidth, outScene.sceneDefaultHeight);
            }
        }
    }

    // 5. Parse Cameras
    for (size_t n = 0; n < data->nodes_count; ++n) {
        const auto& node = data->nodes[n];
        if (node.camera) {
            float worldMat[16];
            cgltf_node_transform_world(&node, worldMat);
            glm::mat4 M = glm::make_mat4(worldMat);
            glm::vec3 pos = glm::vec3(M[3]);
            glm::vec3 forward = -glm::normalize(glm::vec3(M[2]));
            float fov = 45.0f;
            if (node.camera->type == cgltf_camera_type_perspective && node.camera->data.perspective.yfov > 0.0f) {
                fov = glm::degrees(node.camera->data.perspective.yfov);
            }
            outScene.cameras.emplace_back(pos, pos + forward * 5.0f, fov);
        }
    }

    Logger::info("glTF loaded: {} meshes, {} nodes, {} materials, {} lights, {} cameras",
                 outScene.meshes.size(), outScene.nodes.size(), outScene.materials.size(),
                 outScene.lights.size(), outScene.cameras.size());

    cgltf_free(data);
    return true;
}

SceneData GltfLoader::loadSceneData(const std::string& filepath, bool suppressFallbackSun, bool stripStudioBackdrop) {
    GltfScene gltfScene;
    if (!load(filepath, gltfScene)) {
        Logger::warn("GltfLoader: Failed to load '{}', falling back to Cornell Box.", filepath);
        return ProceduralScene::createCornellBox();
    }

    SceneData data;
    data.hasSceneMetadata = gltfScene.hasSceneMetadata;
    data.sceneSourceFormat = gltfScene.sceneSourceFormat;
    data.sceneDefaultSpp = gltfScene.sceneDefaultSpp;
    data.sceneDefaultMaxBounces = gltfScene.sceneDefaultMaxBounces;
    data.sceneDefaultWidth = gltfScene.sceneDefaultWidth;
    data.sceneDefaultHeight = gltfScene.sceneDefaultHeight;
    data.hasFallbackSun = gltfScene.hasFallbackSun;
    data.sceneWarnings = gltfScene.sceneWarnings;

    data.materials = gltfScene.materials;
    if (data.materials.empty()) {
        MaterialGPU defaultMat{};
        defaultMat.albedo = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
        defaultMat.roughness = 0.5f;
        defaultMat.metallic = 0.0f;
        defaultMat.type = MATERIAL_DIFFUSE;
        data.materials.push_back(defaultMat);
    }

    data.lights = gltfScene.lights;
    data.textures = std::move(gltfScene.textures);

    struct MeshInfo {
        std::string name;
        size_t nodeIndex = 0;
        glm::vec3 minBound{1e30f};
        glm::vec3 maxBound{-1e30f};
        uint32_t firstTriangle = 0;
        uint32_t triCount = 0;
    };

    std::vector<size_t> candidateNodeIndices;
    candidateNodeIndices.reserve(gltfScene.nodes.size());
    for (size_t ni = 0; ni < gltfScene.nodes.size(); ++ni) {
        const auto& node = gltfScene.nodes[ni];
        if (node.meshIndex >= 0 && static_cast<size_t>(node.meshIndex) < gltfScene.meshes.size()) {
            candidateNodeIndices.push_back(ni);
        }
    }

    std::vector<MeshInfo> rawMeshInfos(candidateNodeIndices.size());
    auto computeNodeBounds = [&](size_t idx) {
        const size_t ni = candidateNodeIndices[idx];
        const auto& node = gltfScene.nodes[ni];
        const auto& mesh = gltfScene.meshes[node.meshIndex];
        const glm::mat4& M = node.worldTransform;
        MeshInfo mInfo;
        mInfo.name = mesh.name;
        mInfo.nodeIndex = ni;

        for (const auto& prim : mesh.primitives) {
            const size_t primTriCount = !prim.indices.empty()
                ? (prim.indices.size() / 3u)
                : (prim.vertices.size() / 3u);
            if (primTriCount == 0u) continue;
            mInfo.triCount += static_cast<uint32_t>(primTriCount);
            const size_t count = primTriCount * 3u;
            if (!prim.indices.empty()) {
                for (size_t i = 0; i < count; ++i) {
                    const auto& v = prim.vertices[prim.indices[i]];
                    const glm::vec3 wp = glm::vec3(M * glm::vec4(glm::vec3(v.position), 1.0f));
                    mInfo.minBound = glm::min(mInfo.minBound, wp);
                    mInfo.maxBound = glm::max(mInfo.maxBound, wp);
                }
            } else {
                for (size_t i = 0; i < count; ++i) {
                    const auto& v = prim.vertices[i];
                    const glm::vec3 wp = glm::vec3(M * glm::vec4(glm::vec3(v.position), 1.0f));
                    mInfo.minBound = glm::min(mInfo.minBound, wp);
                    mInfo.maxBound = glm::max(mInfo.maxBound, wp);
                }
            }
        }
        rawMeshInfos[idx] = std::move(mInfo);
    };

    const uint32_t numWorkers = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
    if (candidateNodeIndices.size() <= 4 || numWorkers <= 1) {
        for (size_t idx = 0; idx < candidateNodeIndices.size(); ++idx) {
            computeNodeBounds(idx);
        }
    } else {
        uint32_t threadCount = std::min<uint32_t>(numWorkers, static_cast<uint32_t>(candidateNodeIndices.size()));
        std::vector<std::thread> workers;
        workers.reserve(threadCount);
        std::atomic<size_t> nextIdx{0};
        for (uint32_t w = 0; w < threadCount; ++w) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= candidateNodeIndices.size()) break;
                    computeNodeBounds(idx);
                }
            });
        }
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    std::vector<MeshInfo> meshInfos;
    meshInfos.reserve(rawMeshInfos.size());
    for (auto& mi : rawMeshInfos) {
        if (mi.triCount > 0) {
            meshInfos.push_back(std::move(mi));
        }
    }

    // Compute AABB for framing, lighting, and camera scaling
    glm::vec3 minBound(1e30f);
    glm::vec3 maxBound(-1e30f);
    for (const auto& mi : meshInfos) {
        minBound = glm::min(minBound, mi.minBound);
        maxBound = glm::max(maxBound, mi.maxBound);
    }
    if (meshInfos.empty()) {
        minBound = glm::vec3(-1.0f);
        maxBound = glm::vec3(1.0f);
    }

    glm::vec3 extent = maxBound - minBound;
    float fullDiag = glm::length(extent);
    float maxDim = std::max({extent.x, extent.y, extent.z});
    if (maxDim < 1e-4f) maxDim = 2.0f;

    // Detect outlier backdrop/ground plane meshes BEFORE allocating/building triangles
    glm::vec3 focalMin(1e30f);
    glm::vec3 focalMax(-1e30f);
    size_t nonBackdropCount = 0;
    std::vector<bool> isOutlierBackdrop(meshInfos.size(), false);
    std::vector<bool> isExplicitBackdropName(meshInfos.size(), false);

    for (size_t miIdx = 0; miIdx < meshInfos.size(); ++miIdx) {
        const auto& mi = meshInfos[miIdx];
        glm::vec3 mExt = mi.maxBound - mi.minBound;
        float mDiag = glm::length(mExt);
        bool isFlatY = mExt.y < 0.05f * std::max({mExt.x, mExt.z, 0.01f});
        bool isFlatZ = mExt.z < 0.05f * std::max({mExt.x, mExt.y, 0.01f});
        bool coversScene = (mExt.x > 0.65f * extent.x && mExt.z > 0.65f * extent.z) || (mDiag > 0.65f * fullDiag);

        std::string nameLower = mi.name;
        std::transform(nameLower.begin(), nameLower.end(), nameLower.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        bool isNamedBackdrop = (nameLower.find("backdrop") != std::string::npos ||
                                nameLower.find("cyclorama") != std::string::npos ||
                                nameLower.find("sweep") != std::string::npos ||
                                nameLower.find("studio_floor") != std::string::npos ||
                                nameLower.find("studiofloor") != std::string::npos);
        bool isNamedGround = (isNamedBackdrop ||
                              nameLower.find("ground") != std::string::npos ||
                              nameLower.find("floor") != std::string::npos ||
                              nameLower.find("bounce") != std::string::npos ||
                              nameLower.find("mattefloor") != std::string::npos);

        isExplicitBackdropName[miIdx] = isNamedBackdrop;
        if (meshInfos.size() > 1 && (isNamedGround || isFlatY || isFlatZ) && coversScene) {
            isOutlierBackdrop[miIdx] = true;
            continue;
        }

        focalMin = glm::min(focalMin, mi.minBound);
        focalMax = glm::max(focalMax, mi.maxBound);
        nonBackdropCount++;
    }

    if (nonBackdropCount == 0) {
        focalMin = minBound;
        focalMax = maxBound;
    }

    glm::vec3 focalCenter = (focalMin + focalMax) * 0.5f;
    glm::vec3 focalExtent = focalMax - focalMin;
    float focalRadius = std::max(glm::length(focalExtent) * 0.5f, 0.1f);

    // Optional studio backdrop / cyclorama stripping for grounded HDRI lookdev
    std::vector<bool> stripMask(meshInfos.size(), false);
    if (stripStudioBackdrop && meshInfos.size() > 1 && nonBackdropCount > 0) {
        const float focalDiag = glm::length(focalExtent);
        uint32_t keptTrisIfStripped = 0;
        for (size_t miIdx = 0; miIdx < meshInfos.size(); ++miIdx) {
            const auto& mi = meshInfos[miIdx];
            glm::vec3 mExt = mi.maxBound - mi.minBound;
            float mDiag = glm::length(mExt);
            bool oversizedOutlier = isOutlierBackdrop[miIdx] &&
                (mExt.x > 1.8f * std::max(focalExtent.x, 0.1f) ||
                 mExt.z > 1.8f * std::max(focalExtent.z, 0.1f) ||
                 mDiag > 1.8f * std::max(focalDiag, 0.1f));
            if (isExplicitBackdropName[miIdx] || oversizedOutlier) {
                stripMask[miIdx] = true;
                Logger::info("GltfLoader: Stripped studio backdrop mesh '{}' ({} triangles) for grounded HDRI dome.",
                             mi.name, mi.triCount);
            } else {
                keptTrisIfStripped += mi.triCount;
            }
        }
        if (keptTrisIfStripped == 0) {
            std::fill(stripMask.begin(), stripMask.end(), false);
        } else {
            glm::vec3 newMin(1e30f);
            glm::vec3 newMax(-1e30f);
            bool anyKept = false;
            for (size_t miIdx = 0; miIdx < meshInfos.size(); ++miIdx) {
                if (stripMask[miIdx]) continue;
                newMin = glm::min(newMin, meshInfos[miIdx].minBound);
                newMax = glm::max(newMax, meshInfos[miIdx].maxBound);
                anyKept = true;
            }
            if (anyKept) {
                minBound = newMin;
                maxBound = newMax;
                extent = maxBound - minBound;
                fullDiag = glm::length(extent);
            }
        }
    }

    // Build flattened parallel triangle assembly tasks & reserve exact triangle buffer once
    struct TriBuildTask {
        size_t nodeIndex = 0;
        size_t primIndex = 0;
        size_t triStart = 0;
        size_t triCount = 0;
        uint32_t dstOffset = 0;
    };
    std::vector<TriBuildTask> triTasks;
    uint32_t totalKeptTriangles = 0;
    data.meshRanges.reserve(meshInfos.size());

    for (size_t miIdx = 0; miIdx < meshInfos.size(); ++miIdx) {
        if (stripMask[miIdx]) continue;
        const auto& mi = meshInfos[miIdx];
        const auto& node = gltfScene.nodes[mi.nodeIndex];
        const auto& mesh = gltfScene.meshes[node.meshIndex];

        const uint32_t rangeStart = totalKeptTriangles;
        for (size_t pi = 0; pi < mesh.primitives.size(); ++pi) {
            const auto& prim = mesh.primitives[pi];
            const size_t primTriCount = !prim.indices.empty()
                ? (prim.indices.size() / 3u)
                : (prim.vertices.size() / 3u);
            if (primTriCount == 0u) continue;

            constexpr size_t kChunkTris = 8192u;
            for (size_t tOff = 0; tOff < primTriCount; tOff += kChunkTris) {
                const size_t chunk = std::min(kChunkTris, primTriCount - tOff);
                triTasks.push_back(TriBuildTask{
                    mi.nodeIndex,
                    pi,
                    tOff,
                    chunk,
                    totalKeptTriangles
                });
                totalKeptTriangles += static_cast<uint32_t>(chunk);
            }
        }

        MeshRange mr{};
        mr.name = mi.name.empty() ? ("Mesh_" + std::to_string(data.meshRanges.size() + 1)) : mi.name;
        mr.minBound = mi.minBound;
        mr.maxBound = mi.maxBound;
        mr.firstTriangle = rangeStart;
        mr.triangleCount = totalKeptTriangles - rangeStart;
        data.meshRanges.push_back(std::move(mr));
    }

    data.triangles.resize(totalKeptTriangles);

    // Precompute per-material dielectric flag for fused caustic target AABB reduction
    std::vector<uint8_t> isDielectricMat(data.materials.size(), 0);
    for (size_t mIdx = 0; mIdx < data.materials.size(); ++mIdx) {
        const auto& mat = data.materials[mIdx];
        if (mat.type == MATERIAL_DIELECTRIC || mat.transmission > 0.05f) {
            isDielectricMat[mIdx] = 1;
        }
    }

    auto runTriTask = [&](const TriBuildTask& task, bool& localHasDielectric, glm::vec3& localDMin, glm::vec3& localDMax) {
        const auto& node = gltfScene.nodes[task.nodeIndex];
        const auto& mesh = gltfScene.meshes[node.meshIndex];
        const auto& prim = mesh.primitives[task.primIndex];
        const glm::mat4& M = node.worldTransform;
        const glm::mat3 M3 = glm::mat3(M);
        const glm::mat3 normalMatrix = glm::transpose(glm::inverse(M3));
        uint32_t matId = prim.materialIndex;
        if (matId >= data.materials.size()) matId = 0;
        const bool matIsDielectric = (matId < isDielectricMat.size() && isDielectricMat[matId] != 0);

        auto computeTangents = [&](TriangleGPU& tri, const GltfVertex& v0_in, const GltfVertex& v1_in, const GltfVertex& v2_in, const glm::vec3& geoNormal) {
            const bool hasT0 = glm::dot(glm::vec3(v0_in.tangent), glm::vec3(v0_in.tangent)) > 1e-8f;
            const bool hasT1 = glm::dot(glm::vec3(v1_in.tangent), glm::vec3(v1_in.tangent)) > 1e-8f;
            const bool hasT2 = glm::dot(glm::vec3(v2_in.tangent), glm::vec3(v2_in.tangent)) > 1e-8f;

            glm::vec3 defaultTan(1.0f, 0.0f, 0.0f);
            if (!(hasT0 && hasT1 && hasT2)) {
                glm::vec3 p0 = glm::vec3(tri.v0.position);
                glm::vec3 p1 = glm::vec3(tri.v1.position);
                glm::vec3 p2 = glm::vec3(tri.v2.position);
                glm::vec3 e1 = p1 - p0;
                glm::vec3 e2 = p2 - p0;
                glm::vec2 uv0 = glm::vec2(v0_in.position.w, v0_in.normal.w);
                glm::vec2 uv1 = glm::vec2(v1_in.position.w, v1_in.normal.w);
                glm::vec2 uv2 = glm::vec2(v2_in.position.w, v2_in.normal.w);
                glm::vec2 duv1 = uv1 - uv0;
                glm::vec2 duv2 = uv2 - uv0;
                float det = duv1.x * duv2.y - duv2.x * duv1.y;
                if (std::abs(det) > 1e-6f) {
                    defaultTan = glm::normalize((e1 * duv2.y - e2 * duv1.y) / det);
                } else {
                    glm::vec3 up = std::abs(geoNormal.z) < 0.999f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(1.0f, 0.0f, 0.0f);
                    defaultTan = glm::normalize(glm::cross(up, geoNormal));
                }
            }

            auto getVertTangent = [&](const GltfVertex& vert, bool hasAuthored, const glm::vec3& norm) -> glm::vec4 {
                if (hasAuthored) {
                    glm::vec3 worldT = glm::normalize(M3 * glm::vec3(vert.tangent));
                    worldT = glm::normalize(worldT - norm * glm::dot(worldT, norm));
                    float sign = vert.tangent.w != 0.0f ? vert.tangent.w : 1.0f;
                    return glm::vec4(worldT, sign);
                } else {
                    glm::vec3 worldT = glm::normalize(defaultTan - norm * glm::dot(defaultTan, norm));
                    return glm::vec4(worldT, 1.0f);
                }
            };

            tri.v0.tangent = getVertTangent(v0_in, hasT0, glm::vec3(tri.v0.normal));
            tri.v1.tangent = getVertTangent(v1_in, hasT1, glm::vec3(tri.v1.normal));
            tri.v2.tangent = getVertTangent(v2_in, hasT2, glm::vec3(tri.v2.normal));
        };

        const bool hasIndices = !prim.indices.empty();
        for (size_t localT = 0; localT < task.triCount; ++localT) {
            const size_t i = (task.triStart + localT) * 3u;
            const auto& v0_in = hasIndices ? prim.vertices[prim.indices[i]]     : prim.vertices[i];
            const auto& v1_in = hasIndices ? prim.vertices[prim.indices[i + 1]] : prim.vertices[i + 1];
            const auto& v2_in = hasIndices ? prim.vertices[prim.indices[i + 2]] : prim.vertices[i + 2];

            TriangleGPU& tri = data.triangles[task.dstOffset + localT];
            glm::vec4 p0 = M * glm::vec4(glm::vec3(v0_in.position), 1.0f);
            glm::vec4 p1 = M * glm::vec4(glm::vec3(v1_in.position), 1.0f);
            glm::vec4 p2 = M * glm::vec4(glm::vec3(v2_in.position), 1.0f);

            tri.v0.position = glm::vec4(glm::vec3(p0), v0_in.position.w);
            tri.v1.position = glm::vec4(glm::vec3(p1), v1_in.position.w);
            tri.v2.position = glm::vec4(glm::vec3(p2), v2_in.position.w);

            glm::vec3 p0_3 = glm::vec3(p0);
            glm::vec3 p1_3 = glm::vec3(p1);
            glm::vec3 p2_3 = glm::vec3(p2);
            glm::vec3 geoNormal = glm::cross(p1_3 - p0_3, p2_3 - p0_3);
            if (glm::length(geoNormal) > 1e-7f) {
                geoNormal = glm::normalize(geoNormal);
            } else {
                geoNormal = glm::vec3(0.0f, 1.0f, 0.0f);
            }

            glm::vec3 n0 = glm::vec3(v0_in.normal);
            glm::vec3 n1 = glm::vec3(v1_in.normal);
            glm::vec3 n2 = glm::vec3(v2_in.normal);
            tri.v0.normal = glm::vec4(glm::length(n0) < 1e-4f ? geoNormal : glm::normalize(normalMatrix * n0), v0_in.normal.w);
            tri.v1.normal = glm::vec4(glm::length(n1) < 1e-4f ? geoNormal : glm::normalize(normalMatrix * n1), v1_in.normal.w);
            tri.v2.normal = glm::vec4(glm::length(n2) < 1e-4f ? geoNormal : glm::normalize(normalMatrix * n2), v2_in.normal.w);

            computeTangents(tri, v0_in, v1_in, v2_in, geoNormal);
            tri.materialId = matId;
            tri.padding[0] = 0;
            tri.padding[1] = 0;
            tri.padding[2] = 0;

            if (matIsDielectric) {
                localHasDielectric = true;
                localDMin = glm::min(localDMin, glm::min(p0_3, glm::min(p1_3, p2_3)));
                localDMax = glm::max(localDMax, glm::max(p0_3, glm::max(p1_3, p2_3)));
            }
        }
    };

    if (triTasks.size() <= 1 || totalKeptTriangles < 16384u || numWorkers <= 1u) {
        bool localHasDielectric = false;
        glm::vec3 localDMin(1e30f);
        glm::vec3 localDMax(-1e30f);
        for (const auto& task : triTasks) {
            runTriTask(task, localHasDielectric, localDMin, localDMax);
        }
        if (localHasDielectric) {
            data.hasDielectrics = true;
            data.dielectricBoundsMin = localDMin;
            data.dielectricBoundsMax = localDMax;
        }
    } else {
        const uint32_t threadCount = std::min<uint32_t>(numWorkers, static_cast<uint32_t>(triTasks.size()));
        std::vector<std::thread> workers;
        workers.reserve(threadCount);
        std::vector<uint8_t> threadHasDielectric(threadCount, 0);
        std::vector<glm::vec3> threadDMin(threadCount, glm::vec3(1e30f));
        std::vector<glm::vec3> threadDMax(threadCount, glm::vec3(-1e30f));
        std::atomic<size_t> nextTask{0};
        for (uint32_t w = 0; w < threadCount; ++w) {
            workers.emplace_back([&, w]() {
                bool localHas = false;
                glm::vec3 lMin(1e30f);
                glm::vec3 lMax(-1e30f);
                while (true) {
                    size_t tIdx = nextTask.fetch_add(1, std::memory_order_relaxed);
                    if (tIdx >= triTasks.size()) break;
                    runTriTask(triTasks[tIdx], localHas, lMin, lMax);
                }
                if (localHas) {
                    threadHasDielectric[w] = 1;
                    threadDMin[w] = lMin;
                    threadDMax[w] = lMax;
                }
            });
        }
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
        for (uint32_t w = 0; w < threadCount; ++w) {
            if (threadHasDielectric[w]) {
                data.hasDielectrics = true;
                data.dielectricBoundsMin = glm::min(data.dielectricBoundsMin, threadDMin[w]);
                data.dielectricBoundsMax = glm::max(data.dielectricBoundsMax, threadDMax[w]);
            }
        }
    }

    if (data.hasDielectrics) {
        Logger::info("Dielectric Caustic Target Bounding Box: [({:.3f}, {:.3f}, {:.3f}) to ({:.3f}, {:.3f}, {:.3f})]",
                     data.dielectricBoundsMin.x, data.dielectricBoundsMin.y, data.dielectricBoundsMin.z,
                     data.dielectricBoundsMax.x, data.dielectricBoundsMax.y, data.dielectricBoundsMax.z);
    }

    // Identify central target point at (0, Y_center, 0) if within focal bounds, or focalCenter
    glm::vec3 centralTarget = focalCenter;
    if (focalMin.x <= 0.5f && focalMax.x >= -0.5f && focalMin.z <= 0.5f && focalMax.z >= -0.5f) {
        centralTarget = glm::vec3(0.0f, focalCenter.y, 0.0f);
    }

    data.boundsMin = minBound;
    data.boundsMax = maxBound;
    data.focalBoundsMin = focalMin;
    data.focalBoundsMax = focalMax;
    data.focalRadius = focalRadius;
    data.centralTarget = centralTarget;

    // Camera setup
    if (!gltfScene.cameras.empty()) {
        data.hasCamera = true;
        data.cameraPosition = gltfScene.cameras[0].getPosition();
        glm::vec3 camFront = gltfScene.cameras[0].getFront();
        glm::vec3 toCenter = centralTarget - data.cameraPosition;
        float projDist = glm::dot(toCenter, camFront);
        float focalDist = projDist > 0.2f ? projDist : glm::length(toCenter);
        if (focalDist < 0.1f) focalDist = focalRadius;
        data.focalDistance = focalDist;
        data.cameraTarget = data.cameraPosition + camFront * focalDist;
        data.cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);
        data.cameraFov = gltfScene.cameras[0].getFov();
    } else if (!data.triangles.empty()) {
        float fMaxDim = std::max({focalExtent.x, focalExtent.y, focalExtent.z});
        if (fMaxDim < 1e-4f) fMaxDim = 2.0f;
        float dist = (fMaxDim * 0.5f) / std::tan(glm::radians(22.5f));
        data.hasCamera = true;
        data.cameraPosition = focalCenter + glm::vec3(0.0f, fMaxDim * 0.12f, dist * 1.3f);
        data.cameraTarget = focalCenter;
        data.focalDistance = dist * 1.3f;
        data.cameraUp = glm::vec3(0.0f, 1.0f, 0.0f);
        data.cameraFov = 45.0f;
    }

    float effectiveScale = std::clamp(focalRadius, 0.25f * data.focalDistance, 2.5f * data.focalDistance);
    data.sceneRadius = effectiveScale;

    // glTF 2.1 physical emissive mesh light extraction
    // Scan baked world-space triangles for emissive materials (KHR_materials_emissive_strength)
    // and convert them to physical area lights for direct MIS sampling.
    // Coplanar adjacent triangle pairs sharing a diagonal are paired into exact LIGHT_AREA_QUADs
    // to prevent diagonal stretching and phantom light penetration through occluders.
    struct EmissiveTriInfo {
        glm::vec3 v0, v1, v2;
        glm::vec3 geoNormal;
        glm::vec3 em;
        uint32_t materialId;
        float area;
        bool paired = false;
    };
    auto sampleTextureRgb = [](const TextureData& tex, float u, float v) -> glm::vec3 {
        if (tex.width == 0u || tex.height == 0u || tex.pixels.size() < static_cast<size_t>(tex.width) * tex.height * 4u) {
            return glm::vec3(0.0f);
        }
        float fu = u - std::floor(u);
        float fv = v - std::floor(v);
        uint32_t px = std::min(static_cast<uint32_t>(fu * static_cast<float>(tex.width)), tex.width - 1u);
        uint32_t py = std::min(static_cast<uint32_t>(fv * static_cast<float>(tex.height)), tex.height - 1u);
        const size_t off = (static_cast<size_t>(py) * tex.width + px) * 4u;
        auto toLinear = [isSrgb = tex.isSrgb](uint8_t byteVal) -> float {
            float c = static_cast<float>(byteVal) * (1.0f / 255.0f);
            if (!isSrgb) return c;
            return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
        };
        return glm::vec3(toLinear(tex.pixels[off + 0]), toLinear(tex.pixels[off + 1]), toLinear(tex.pixels[off + 2]));
    };

    std::vector<EmissiveTriInfo> candTris;
    std::vector<uint8_t> isExplicitEmissiveMat(data.materials.size(), 0);
    bool anyExplicitEmissiveMat = false;
    for (size_t mIdx = 0; mIdx < data.materials.size(); ++mIdx) {
        const auto& mat = data.materials[mIdx];
        float emPower = glm::length(glm::vec3(mat.emissive));
        bool hasEmissiveTex = (mat.emissiveTex > 0u && mat.emissiveTex <= data.textures.size() &&
                               !data.textures[mat.emissiveTex - 1u].pixels.empty());
        bool isExplicitLight = false;
        if (hasEmissiveTex) {
            // Only extract textured emitters with genuine HDR emissive strength (>= 5.0),
            // leaving SDR [1,1,1] emissive decals/LEDs/signs untouched.
            isExplicitLight = (emPower >= 5.0f);
        } else if (gltfScene.lights.empty()) {
            isExplicitLight = (mat.type == MATERIAL_EMISSIVE) ||
                              (emPower >= 2.0f && mat.albedoTex == 0 && mat.mrTex == 0) ||
                              (emPower >= 5.0f);
        } else {
            isExplicitLight = (emPower >= 5.0f);
        }
        if (isExplicitLight) {
            isExplicitEmissiveMat[mIdx] = 1;
            anyExplicitEmissiveMat = true;
        }
    }

    if (anyExplicitEmissiveMat) {
        for (const auto& tri : data.triangles) {
            if (tri.materialId < data.materials.size() && isExplicitEmissiveMat[tri.materialId]) {
                const auto& mat = data.materials[tri.materialId];
                glm::vec3 em = glm::vec3(mat.emissive);
                if (mat.emissiveTex > 0u && mat.emissiveTex <= data.textures.size() &&
                    !data.textures[mat.emissiveTex - 1u].pixels.empty()) {
                    const auto& emTex = data.textures[mat.emissiveTex - 1u];
                    glm::vec2 uv0(tri.v0.position.w, tri.v0.normal.w);
                    glm::vec2 uv1(tri.v1.position.w, tri.v1.normal.w);
                    glm::vec2 uv2(tri.v2.position.w, tri.v2.normal.w);
                    glm::vec2 uvC = (uv0 + uv1 + uv2) * (1.0f / 3.0f);
                    glm::vec3 texRgb = 0.25f * (
                        sampleTextureRgb(emTex, uvC.x, uvC.y) +
                        sampleTextureRgb(emTex, 0.5f * (uv0.x + uvC.x), 0.5f * (uv0.y + uvC.y)) +
                        sampleTextureRgb(emTex, 0.5f * (uv1.x + uvC.x), 0.5f * (uv1.y + uvC.y)) +
                        sampleTextureRgb(emTex, 0.5f * (uv2.x + uvC.x), 0.5f * (uv2.y + uvC.y))
                    );
                    em *= texRgb;
                    if (std::max({em.r, em.g, em.b}) < 1.0f) {
                        continue;
                    }
                }
                glm::vec3 p0 = glm::vec3(tri.v0.position);
                glm::vec3 p1 = glm::vec3(tri.v1.position);
                glm::vec3 p2 = glm::vec3(tri.v2.position);
                glm::vec3 n = glm::cross(p1 - p0, p2 - p0);
                float lenN = glm::length(n);
                if (lenN > 1e-6f) {
                    EmissiveTriInfo info{};
                    info.v0 = p0;
                    info.v1 = p1;
                    info.v2 = p2;
                    info.geoNormal = n / lenN;
                    info.em = em;
                    info.materialId = tri.materialId;
                    info.area = 0.5f * lenN;
                    info.paired = false;
                    candTris.push_back(info);
                }
            }
        }
    }

    std::vector<LightGPU> emissiveMeshLights;
    auto closePts = [](const glm::vec3& a, const glm::vec3& b) {
        return glm::dot(a - b, a - b) < 1e-6f;
    };

    // 1. Pair coplanar adjacent triangles that form planar parallelograms / rectangles (bypass if N > 2000 to avoid CPU stalls)
    if (candTris.size() <= 2000) {
        for (size_t i = 0; i < candTris.size(); ++i) {
        if (candTris[i].paired) continue;
        const auto& t1 = candTris[i];
        std::array<glm::vec3, 3> v1 = { t1.v0, t1.v1, t1.v2 };

        for (size_t j = i + 1; j < candTris.size(); ++j) {
            if (candTris[j].paired) continue;
            const auto& t2 = candTris[j];
            if (t1.materialId != t2.materialId) continue;
            if (glm::length(t1.em - t2.em) > 0.05f * std::max(glm::length(t1.em), 1.0f)) continue;
            if (glm::dot(t1.geoNormal, t2.geoNormal) < 0.999f) continue;

            std::array<glm::vec3, 3> v2 = { t2.v0, t2.v1, t2.v2 };
            std::vector<glm::vec3> shared;
            std::vector<glm::vec3> unshared1;
            for (const auto& a : v1) {
                bool matched = false;
                for (const auto& b : v2) {
                    if (closePts(a, b)) {
                        shared.push_back(a);
                        matched = true;
                        break;
                    }
                }
                if (!matched) unshared1.push_back(a);
            }

            if (shared.size() == 2 && unshared1.size() == 1) {
                std::vector<glm::vec3> unshared2;
                for (const auto& b : v2) {
                    bool matched = false;
                    for (const auto& s : shared) {
                        if (closePts(b, s)) {
                            matched = true;
                            break;
                        }
                    }
                    if (!matched) unshared2.push_back(b);
                }

                if (unshared2.size() == 1) {
                    glm::vec3 e0 = shared[0];
                    glm::vec3 e1 = shared[1];
                    glm::vec3 vA = unshared1[0];
                    glm::vec3 vB = unshared2[0];

                    // Parallelogram diagonal bisection check:
                    // Diagonals e0-e1 and vA-vB bisect each other <=> e0 + e1 == vA + vB
                    float diagErr = glm::length((e0 + e1) - (vA + vB));
                    float scale = std::max({ glm::length(vA - e0), glm::length(vB - e0), glm::length(e1 - e0), 1e-4f });

                    if (diagErr / scale <= 1e-3f) {
                        glm::vec3 u = vA - e0;
                        glm::vec3 v = vB - e0;
                        glm::vec3 quadN = glm::cross(u, v);
                        float quadArea = glm::length(quadN);
                        if (quadArea > 1e-6f) {
                            if (glm::dot(quadN, t1.geoNormal) < 0.0f) {
                                std::swap(u, v);
                                quadN = -quadN;
                            }
                            LightGPU light{};
                            light.position = glm::vec4(e0, LIGHT_AREA_QUAD);
                            light.u = glm::vec4(u, 0.0f);
                            light.v = glm::vec4(v, 0.0f);
                            light.normal = glm::vec4(quadN / quadArea, 0.0f);
                            light.emission = glm::vec4(t1.em, quadArea);
                            emissiveMeshLights.push_back(light);

                            candTris[i].paired = true;
                            candTris[j].paired = true;
                            break;
                        }
                    }
                }
            }
        }
    }
    }

    // 2. Fallback for remaining unpaired isolated triangles
    for (size_t i = 0; i < candTris.size(); ++i) {
        if (!candTris[i].paired) {
            const auto& t = candTris[i];
            glm::vec3 p0 = t.v0;
            glm::vec3 u = t.v1 - t.v0;
            glm::vec3 v = t.v2 - t.v0;
            glm::vec3 n = glm::cross(u, v);
            float lenN = glm::length(n);
            if (lenN > 1e-6f) {
                LightGPU light{};
                light.position = glm::vec4(p0, LIGHT_AREA_TRIANGLE);
                light.u = glm::vec4(u, 0.0f);
                light.v = glm::vec4(v, 0.0f);
                light.normal = glm::vec4(n / lenN, 0.0f);
                light.emission = glm::vec4(t.em, t.area);
                emissiveMeshLights.push_back(light);
            }
        }
    }

    if (!emissiveMeshLights.empty()) {
        Logger::info("Extracted {} physical emissive mesh lights from scene geometry", emissiveMeshLights.size());
        for (const auto& l : emissiveMeshLights) {
            data.lights.push_back(l);
        }
    }

    // If the glTF had neither punctual lights, physical emissive mesh lights,
    // nor metadata lights, add a directional sun light matching the procedural sky dome
    // (unless an explicit HDRI environment map is active).
    if (data.lights.empty() && !suppressFallbackSun) {
        glm::vec3 sunDir = glm::normalize(glm::vec3(0.5f, 0.7f, 0.5f));
        LightGPU sunLight{};
        sunLight.position = glm::vec4(0.0f, 0.0f, 0.0f, LIGHT_DIRECTIONAL);
        sunLight.normal = glm::vec4(sunDir, 0.0f);
        sunLight.emission = glm::vec4(12.0f, 11.5f, 10.0f, 1.0f);
        data.lights.push_back(sunLight);

        data.hasFallbackSun = true;
        data.sceneWarnings.push_back("Synthetic Directional Sun active (no lights or emissive sources in scene asset)");
        Logger::info("GltfLoader: Scene had no lights; generated directional sun fallback matching procedural sky");
    } else if (data.lights.empty() && suppressFallbackSun) {
        Logger::info("GltfLoader: Skipping fallback directional sun because an HDRI environment map is active.");
    }

    Logger::info("GltfLoader generated SceneData: {} Triangles, {} Materials, {} Lights",
                 data.triangles.size(), data.materials.size(), data.lights.size());

    return data;
}

} // namespace pathways
