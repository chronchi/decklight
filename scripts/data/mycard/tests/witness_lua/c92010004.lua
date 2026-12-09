-- ADR 0013 witness fixture A2 (reader): a later card whose public bit depends on the earlier
-- card's effect id being re-assigned by effect::is_available inside the same legacy query.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	e:SetCondition(s.cond)
	c:RegisterEffect(e)
end
function s.cond(e)
	if not PW_EFFECT_A or PW_EFFECT_A_INIT == nil then return false end
	return PW_EFFECT_A:GetFieldID() ~= PW_EFFECT_A_INIT
end
