-- ADR 0013 witness fixture A2 (reader): a later card whose public bit depends on the flag that
-- the earlier card's condition writes inside the same legacy query.
local s,id=GetID()
function s.initial_effect(c)
	local e=Effect.CreateEffect(c)
	e:SetType(EFFECT_TYPE_SINGLE)
	e:SetCode(EFFECT_PUBLIC)
	e:SetCondition(s.cond)
	c:RegisterEffect(e)
end
function s.cond(e)
	if not PW_ARMED then return false end
	return PW_FLAG ~= nil
end
