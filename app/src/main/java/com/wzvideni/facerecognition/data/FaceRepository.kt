package com.wzvideni.facerecognition.data

import android.content.Context
import com.google.gson.Gson
import com.google.gson.reflect.TypeToken
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import java.util.UUID

class FaceRepository(context: Context) {
    private val prefs = context.getSharedPreferences("face_db_prefs", Context.MODE_PRIVATE)
    private val gson = Gson()

    private val _usersFlow = MutableStateFlow<List<FaceUser>>(emptyList())
    val usersFlow: StateFlow<List<FaceUser>> = _usersFlow.asStateFlow()

    init {
        loadUsers()
    }

    private fun loadUsers() {
        val json = prefs.getString(KEY_USERS, null)
        if (json.isNullOrEmpty()) {
            _usersFlow.value = emptyList()
        } else {
            try {
                val type = object : TypeToken<List<FaceUser>>() {}.type
                val list: List<FaceUser> = gson.fromJson(json, type) ?: emptyList()
                _usersFlow.value = list
            } catch (e: Exception) {
                _usersFlow.value = emptyList()
            }
        }
    }

    private fun saveUsers(list: List<FaceUser>) {
        _usersFlow.value = list
        val json = gson.toJson(list)
        prefs.edit().putString(KEY_USERS, json).apply()
    }

    fun addUser(name: String, feature: FloatArray, photoBase64: String? = null): FaceUser {
        val user = FaceUser(
            id = UUID.randomUUID().toString(),
            name = name,
            feature = feature.toList(),
            photoBase64 = photoBase64
        )
        val currentList = _usersFlow.value.toMutableList()
        currentList.add(0, user)
        saveUsers(currentList)
        return user
    }

    fun deleteUser(id: String) {
        val currentList = _usersFlow.value.filter { it.id != id }
        saveUsers(currentList)
    }

    fun clearAll() {
        saveUsers(emptyList())
    }

    companion object {
        private const val KEY_USERS = "enrolled_face_users"
    }
}
